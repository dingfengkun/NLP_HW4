import os
import argparse
from tqdm import tqdm

import torch
import torch.nn as nn
import numpy as np
import wandb
import sys
from transformers import T5TokenizerFast
from t5_utils import initialize_model, initialize_optimizer_and_scheduler, save_model, load_model_from_checkpoint, setup_wandb
from transformers import GenerationConfig
from load_data import load_t5_data
from utils import compute_metrics, save_queries_and_records

DEVICE = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
PAD_IDX = 0
MAX_DEC_LEN = 128  # or 256

def get_args():
    '''
    Arguments for training. You may choose to change or extend these as you see fit.
    '''
    parser = argparse.ArgumentParser(description='T5 training loop')

    # Model hyperparameters
    parser.add_argument('--finetune', action='store_true', help="Whether to finetune T5 or not")
    
    # Training hyperparameters
    parser.add_argument('--optimizer_type', type=str, default="AdamW", choices=["AdamW"],
                        help="What optimizer to use")
    parser.add_argument('--learning_rate', type=float, default=1e-1)
    parser.add_argument('--weight_decay', type=float, default=0)

    parser.add_argument('--scheduler_type', type=str, default="cosine", choices=["none", "cosine", "linear"],
                        help="Whether to use a LR scheduler and what type to use if so")
    parser.add_argument('--num_warmup_epochs', type=int, default=0,
                        help="How many epochs to warm up the learning rate for if using a scheduler")
    parser.add_argument('--max_n_epochs', type=int, default=0,
                        help="How many epochs to train the model for")
    parser.add_argument('--patience_epochs', type=int, default=0,
                        help="If validation performance stops improving, how many epochs should we wait before stopping?")

    parser.add_argument('--use_wandb', action='store_true',
                        help="If set, we will use wandb to keep track of experiments")
    parser.add_argument('--experiment_name', type=str, default='experiment',
                        help="How should we name this experiment?")

    # Data hyperparameters
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--test_batch_size', type=int, default=16)
    parser.add_argument("--save_dir", type=str, default="checkpoints", help="Directory to save checkpoints")
    args = parser.parse_args()
    return args

def train(args, model, train_loader, dev_loader, optimizer, scheduler):
    best_f1 = -1
    epochs_since_improvement = 0

    model_type = 'ft' if args.finetune else 'scr'
    checkpoint_dir = os.path.join('checkpoints', f'{model_type}_experiments', args.experiment_name)
    os.makedirs(checkpoint_dir, exist_ok=True)
    args.checkpoint_dir = checkpoint_dir
    start_epoch = 0
    # ======== Added for auto-resume =========
    latest_ckpt = os.path.join(checkpoint_dir, "latest.pt")
    if os.path.exists(latest_ckpt):
        print(f" Found checkpoint! Resuming from {latest_ckpt}")
        state_dict = torch.load(latest_ckpt, map_location=DEVICE)
        model.load_state_dict(state_dict['model_state_dict'])
        optimizer.load_state_dict(state_dict['optimizer_state_dict'])
        scheduler.load_state_dict(state_dict['scheduler_state_dict'])
        start_epoch = state_dict['epoch'] + 1
    else:
        print(" No checkpoint found, starting fresh training.")
    # ========================================

    # ======== Use required naming convention for dev results ========
    gt_sql_path = os.path.join(f'data/dev.sql')
    gt_record_path = os.path.join(f'records/ground_truth_dev.pkl')
    model_sql_path = os.path.join(f'results/t5_ft_dev.sql')
    model_record_path = os.path.join(f'records/t5_ft_dev.pkl')
    # ================================================================

    for epoch in range(start_epoch,args.max_n_epochs):
        tr_loss = train_epoch(args, model, train_loader, optimizer, scheduler)
        print(f"Epoch {epoch}: Average train loss was {tr_loss}",flush=True)

        eval_loss, record_f1, record_em, sql_em, error_rate = eval_epoch(args, model, dev_loader,
                                                                         gt_sql_path, model_sql_path,
                                                                         gt_record_path, model_record_path)
    
        print(f"Epoch {epoch}: Dev loss: {eval_loss}, Record F1: {record_f1}, Record EM: {record_em}, SQL EM: {sql_em}")
        print(f"Epoch {epoch}: {error_rate*100:.2f}% of the generated outputs led to SQL errors")

        if args.use_wandb:
            result_dict = {
                'train/loss' : tr_loss,
                'dev/loss' : eval_loss,
                'dev/record_f1' : record_f1,
                'dev/record_em' : record_em,
                'dev/sql_em' : sql_em,
                'dev/error_rate' : error_rate,
            }
            wandb.log(result_dict, step=epoch)

        # ======== Auto save every epoch ========
        torch.save({
            'epoch': epoch,  
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict() if scheduler else None,
            'best_f1': best_f1,
        }, latest_ckpt)
        print(f"Saved latest checkpoint after epoch {epoch}")
        # =======================================

        if record_f1 > best_f1:
            best_f1 = record_f1
            epochs_since_improvement = 0
            torch.save(model.state_dict(), os.path.join(checkpoint_dir, "best.pt"))
            print(f"New best model saved at epoch {epoch} (F1={record_f1:.4f})")
        else:
            epochs_since_improvement += 1

        if epochs_since_improvement >= args.patience_epochs:
            print("Early stopping triggered.")
            break

def train_epoch(args, model, train_loader, optimizer, scheduler):
    model.train()
    total_loss = 0
    total_tokens = 0
    criterion = nn.CrossEntropyLoss()

    for encoder_input, encoder_mask, decoder_input, decoder_targets, _ in tqdm(train_loader):
        optimizer.zero_grad()
        encoder_input = encoder_input.to(DEVICE)
        encoder_mask = encoder_mask.to(DEVICE)
        decoder_input = decoder_input.to(DEVICE)
        decoder_targets = decoder_targets.to(DEVICE)

        logits = model(
            input_ids=encoder_input,
            attention_mask=encoder_mask,
            decoder_input_ids=decoder_input,
        )['logits']

        non_pad = decoder_targets != PAD_IDX
        loss = criterion(logits[non_pad], decoder_targets[non_pad])
        loss.backward()
        optimizer.step()
        if scheduler is not None: 
            scheduler.step()

        with torch.no_grad():
            num_tokens = torch.sum(non_pad).item()
            total_loss += loss.item() * num_tokens
            total_tokens += num_tokens

    return total_loss / total_tokens

@torch.no_grad()        
def eval_epoch(args, model, dev_loader, gt_sql_pth, model_sql_path, gt_record_path, model_record_path):
    model.eval()
    tokenizer = T5TokenizerFast.from_pretrained("google-t5/t5-small")

    total_loss, total_tokens = 0.0, 0
    all_pred_sql = []

    for encoder_input, encoder_mask, decoder_input, decoder_targets, init_dec in tqdm(dev_loader):
        encoder_input = encoder_input.to(DEVICE)
        encoder_mask = encoder_mask.to(DEVICE)
        decoder_targets = decoder_targets.to(DEVICE)
        decoder_targets[decoder_targets == tokenizer.pad_token_id] = -100

        outputs = model(
            input_ids=encoder_input,
            attention_mask=encoder_mask,
            labels=decoder_targets
        )
        loss = outputs.loss
        num_tok = torch.sum(decoder_targets != -100).item()
        total_loss += loss.item() * num_tok
        total_tokens += num_tok

        gen_ids = model.generate(
            input_ids=encoder_input,
            attention_mask=encoder_mask,
            max_length=256,
            num_beams=4,
            early_stopping=True,
            repetition_penalty=2.5, 
        )

        pred_sql = tokenizer.batch_decode(gen_ids, skip_special_tokens=True)
        pred_sql = [s.strip() for s in pred_sql]
        all_pred_sql.extend(pred_sql)

    avg_loss = total_loss / max(1, total_tokens)
    print("Start to save queries and records!")
    save_queries_and_records(all_pred_sql, model_sql_path, model_record_path)
    print("Finish saving queries and records!")
    sql_em, record_em, record_f1, error_msgs = compute_metrics(
        gt_sql_pth, model_sql_path, gt_record_path, model_record_path
    )

    error_rate = np.mean([1 if msg != "" else 0 for msg in error_msgs])

    return avg_loss, record_em, record_f1, sql_em, error_rate

@torch.no_grad()        
def test_inference(args, model, test_loader, model_sql_path, model_record_path):
    model.eval()
    tokenizer = T5TokenizerFast.from_pretrained("google-t5/t5-small")
    all_pred_sql = []

    for batch_idx, (encoder_input, encoder_mask, init_dec) in enumerate(
        tqdm(test_loader, desc="Generating SQL on test set", leave=True)
    ):
        encoder_input = encoder_input.to(DEVICE)
        encoder_mask = encoder_mask.to(DEVICE)

        gen_ids = model.generate(
            input_ids=encoder_input,
            attention_mask=encoder_mask,
            max_length=128,
            num_beams=2,
            no_repeat_ngram_size=4,
            repetition_penalty=2.5,
            early_stopping=True
        )
        pred_sql = tokenizer.batch_decode(gen_ids, skip_special_tokens=True)
        pred_sql = [s.strip() for s in pred_sql]
        all_pred_sql.extend(pred_sql)
    tqdm._instances.clear() 
    print("Start computing records...")
    save_queries_and_records(all_pred_sql, model_sql_path, model_record_path)


def print_error_samples(gt_sql_path, pred_sql_path, query_path, num_examples=20):
    print("\n=== Error Samples (Qualitative Analysis) ===")

    # 原始 Query (来自 dev.nl)
    with open(query_path, "r") as f:
        queries = [line.strip() for line in f.readlines()]

    # Gold SQL (来自 dev.sql)
    with open(gt_sql_path, "r") as f:
        gold_sql = [line.strip() for line in f.readlines()]

    # Predicted SQL (来自 results/t5_ft_dev.sql)
    with open(pred_sql_path, "r") as f:
        pred_sql = [line.strip() for line in f.readlines()]

    error_count = 0
    for i, (gold, pred) in enumerate(zip(gold_sql, pred_sql)):
        if gold != pred:
            print(f"\n--- Error #{error_count+1} ---")
            print(f"Query: {queries[i]}")
            print(f"Gold SQL: {gold}")
            print(f"Pred SQL: {pred}")
            error_count += 1

            if error_count >= num_examples:
                break

    print("\n=== End Error Samples ===\n")

def main():
    args = get_args()
    if args.use_wandb:
        setup_wandb(args)

    train_loader, dev_loader, test_loader = load_t5_data(args.batch_size, args.test_batch_size)
    model = initialize_model(args)
    optimizer, scheduler = initialize_optimizer_and_scheduler(args, model, len(train_loader))

    # Train 
    train(args, model, train_loader, dev_loader, optimizer, scheduler)

    # Evaluate
    model = load_model_from_checkpoint(args, best=True)
    model.eval()
    
    # Dev set (keep consistent naming)
    # experiment_name = 'ft_experiment'
    # model_type = 'ft' if args.finetune else 'scr'
    print("Finish training" )
    gt_sql_path = os.path.join(f'data/dev.sql')
    gt_record_path = os.path.join(f'records/ground_truth_dev.pkl')
    model_sql_path = os.path.join(f'results/t5_ft_dev.sql')
    model_record_path = os.path.join(f'records/t5_ft_dev.pkl')
    dev_loss, dev_record_em, dev_record_f1, dev_sql_em, dev_error_rate = eval_epoch(args, model, dev_loader,
                                                                                    gt_sql_path, model_sql_path,
                                                                                    gt_record_path, model_record_path)
    print(f"Dev set results: Loss: {dev_loss}, Record F1: {dev_record_f1}, Record EM: {dev_record_em}, SQL EM: {dev_sql_em}")
    print(f"Dev set results: {dev_error_rate*100:.2f}% of the generated outputs led to SQL errors")

    # Test set (use required naming)
    model_sql_path = os.path.join(f'results/t5_ft_experiment_test.sql')
    model_record_path = os.path.join(f'records/t5_ft_experiment_test.pkl')
    test_inference(args, model, test_loader, model_sql_path, model_record_path)
    print("Compelete")

    print_error_samples(
    gt_sql_path="data/dev.sql",
    pred_sql_path="results/t5_ft_dev.sql",
    query_path="data/dev.nl",
    num_examples=20
    )
    # sys.exit()
if __name__ == "__main__":
    main()
