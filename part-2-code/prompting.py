import os, argparse, random
from tqdm import tqdm

import torch
from transformers import GemmaTokenizerFast, GemmaForCausalLM
from transformers import GemmaTokenizer, AutoModelForCausalLM
from transformers import BitsAndBytesConfig

from utils import set_random_seeds, compute_metrics, save_queries_and_records, compute_records
from prompting_utils import read_schema, extract_sql_query, save_logs
from load_data import load_prompting_data

DEVICE = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu') # you can add mps


def get_args():
    '''
    Arguments for prompting. You may choose to change or extend these as you see fit.
    '''
    parser = argparse.ArgumentParser(
        description='Text-to-SQL experiments with prompting.')

    parser.add_argument('-s', '--shot', type=int, default=0,
                        help='Number of examples for k-shot learning (0 for zero-shot)')
    parser.add_argument('-p', '--ptype', type=int, default=0,
                        help='Prompt type')
    parser.add_argument('-m', '--model', type=str, default='gemma',
                        help='Model to use for prompting: gemma (gemma-1.1-2b-it) or codegemma (codegemma-7b-it)')
    parser.add_argument('-q', '--quantization', action='store_true',
                        help='Use a quantized version of the model (e.g. 4bits)')

    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed to help reproducibility')
    parser.add_argument('--experiment_name', type=str, default='experiment',
                        help="How should we name this experiment?")
    args = parser.parse_args()
    return args


def create_prompt(sentence, k):
    '''
    Function for creating a prompt for zero or few-shot prompting.

    Add/modify the arguments as needed.

    Inputs:
        * sentence (str): A text string
        * k (int): Number of examples in k-shot prompting
    '''
    examples = [
        ("List all employees older than 30.", "SELECT name FROM employee WHERE age > 30;"),
        ("Show all departments with more than 5 people.", "SELECT name FROM department WHERE num_people > 5;")
    ]
    prompt = "You are an expert in SQL. Translate English to SQL.\n\n"
    if k > 0:
        for i in range(min(k, len(examples))):
            q, sql = examples[i]
            prompt += f"Question: {q}\nSQL: {sql}\n\n"
    prompt += f"Question: {sentence}\nSQL:"
    return prompt

def exp_kshot(tokenizer, model, inputs, k):
    '''
    k-shot prompting experiments using the provided model and tokenizer. 
    This function generates SQL queries from text prompts and evaluates their accuracy.

    Add/modify the arguments and code as needed.

    Inputs:
        * tokenizer
        * model
        * inputs (List[str]): A list of text strings
        * k (int): Number of examples in k-shot prompting
    '''
    raw_outputs = []
    extracted_queries = []

    for i, sentence in tqdm(enumerate(inputs)):
        prompt = create_prompt(sentence, k) # Looking at the prompt may also help

        input_ids = tokenizer(prompt, return_tensors="pt").to(DEVICE)
        outputs = model.generate(**input_ids, max_new_tokens=256,temperature=0.0) # You should set MAX_NEW_TOKENS
        response = tokenizer.decode(outputs[0],skip_special_tokens=True) # How does the response look like? You may need to parse it
        raw_outputs.append(response)

        # Extract the SQL query
        extracted_query = extract_sql_query(response)
        extracted_queries.append(extracted_query)
    return raw_outputs, extracted_queries



def eval_outputs(eval_x, eval_y, gt_path, model_path, gt_query_records, model_query_records):
    save_queries_and_records(model_path, eval_x, eval_y)
    sql_em, record_em, record_f1, model_error_msgs = compute_metrics(
        gt_path, model_path, gt_query_records, model_query_records
    )
    error_rate = len(model_error_msgs) / len(eval_x) if len(eval_x) > 0 else 0.0
    return sql_em, record_em, record_f1, model_error_msgs, error_rate


def initialize_model_and_tokenizer(model_name, to_quantize=False):
    '''
    Args:
        * model_name (str): Model name ("gemma" or "codegemma").
        * to_quantize (bool): Use a quantized version of the model (e.g. 4bits)
    
    To access to the model on HuggingFace, you need to log in and review the 
    conditions and access the model's content.
    '''
    if model_name == "gemma":
        model_id = "google/gemma-1.1-2b-it"
        tokenizer = GemmaTokenizerFast.from_pretrained(model_id)
        # Native weights exported in bfloat16 precision, but you can use a different precision if needed
        model = GemmaForCausalLM.from_pretrained(
            model_id,
            torch_dtype=torch.bfloat16, 
        ).to(DEVICE)
    elif model_name == "codegemma":
        model_id = "google/codegemma-7b-it"
        tokenizer = GemmaTokenizer.from_pretrained(model_id)
        if to_quantize:
            nf4_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4", # 4-bit quantization
            )
            model = AutoModelForCausalLM.from_pretrained(model_id,
                                                        torch_dtype=torch.bfloat16,
                                                        config=nf4_config).to(DEVICE)
        else:
            model = AutoModelForCausalLM.from_pretrained(model_id,
                                                        torch_dtype=torch.bfloat16).to(DEVICE)
    return tokenizer, model

def main():
    '''
    Main pipeline for k-shot prompting SQL generation experiments.
    This code performs evaluation on both dev and test splits using a chosen LLM.
    You can modify or extend this pipeline as needed.
    '''
    args = get_args()
    shot = args.shot                    # number of shots (k)
    ptype = args.ptype                  # prompt type (if applicable)
    model_name = args.model             # model name (e.g., 'gemma', 'gpt-neo', etc.)
    to_quantize = args.quantization     # whether to quantize
    experiment_name = args.experiment_name
    set_random_seeds(args.seed)

    # -------------------------
    # Load dataset
    # -------------------------
    data_folder = 'data'
    train_x, train_y, dev_x, dev_y, test_x = load_prompting_data(data_folder)

    # -------------------------
    # Initialize model & tokenizer
    # -------------------------
    tokenizer, model = initialize_model_and_tokenizer(model_name, to_quantize)
    model.to(DEVICE)

    # -------------------------
    # Evaluate on both dev and test splits
    # -------------------------
    for eval_split in ["dev", "test"]:
        eval_x, eval_y = (dev_x, dev_y) if eval_split == "dev" else (test_x, None)
        print(f"\n=== Evaluating {eval_split} set with {shot}-shot prompting ===")

        # Run k-shot prompting experiment
        raw_outputs, extracted_queries = exp_kshot(tokenizer, model, eval_x, k=shot)

        # ----------------------------------------------------
        # Save model outputs
        # ----------------------------------------------------
        model_sql_path = os.path.join(f"results/{model_name}_{experiment_name}_{eval_split}.sql")
        model_record_path = os.path.join(f"records/{model_name}_{experiment_name}_{eval_split}.pkl")

        # Write the generated SQL queries to file
        os.makedirs("results", exist_ok=True)
        with open(model_sql_path, "w") as f:
            for query in extracted_queries:
                f.write(query.strip() + "\n")

        # Optionally compute record-level metrics
        gt_sql_path = os.path.join(f"data/{eval_split}.sql")
        gt_record_path = os.path.join(f"records/{eval_split}_gt_records.pkl")

        sql_em, record_em, record_f1, model_error_msgs, error_rate = eval_outputs(
            eval_x, eval_y, gt_sql_path, model_sql_path, gt_record_path, model_record_path
        )

        # ----------------------------------------------------
        # Print results summary
        # ----------------------------------------------------
        print(f"{eval_split} set results:")
        print(f"  SQL Exact Match (SQL EM): {sql_em:.4f}")
        print(f"  Record Exact Match (Record EM): {record_em:.4f}")
        print(f"  Record F1: {record_f1:.4f}")
        print(f"  SQL Error Rate: {error_rate*100:.2f}%")

        # ----------------------------------------------------
        # Save logs (optional)
        # ----------------------------------------------------
        os.makedirs("logs", exist_ok=True)
        log_path = os.path.join(f"logs/{model_name}_{experiment_name}_{eval_split}.log")
        save_logs(log_path, sql_em, record_em, record_f1, model_error_msgs)

    print("Completed successfully.")



if __name__ == "__main__":
    main()