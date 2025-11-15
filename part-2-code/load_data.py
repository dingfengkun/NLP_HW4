import os, random, re, string
from collections import Counter
from tqdm import tqdm
import pickle

from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence

import nltk
nltk.download('punkt')
from transformers import T5TokenizerFast
import torch

PAD_IDX = 0

class T5Dataset(Dataset):

    def __init__(self, data_folder, split):
        '''
        Skeleton for the class for performing data processing for the T5 model.

        Some tips for implementation:
            * You should be using the 'google-t5/t5-small' tokenizer checkpoint to tokenize both
              the encoder and decoder output. 
            * You want to provide the decoder some beginning of sentence token. Any extra-id on the
              T5Tokenizer should serve that purpose.
            * Class behavior should be different on the test set.
        '''
        self.data_folder = data_folder
        self.split = split
        self.tokenizer = T5TokenizerFast.from_pretrained("google-t5/t5-small")
        self.encoder_inputs, self.decoder_inputs, self.decoder_targets = self.process_data(data_folder, split, self.tokenizer)

    
    def process_data(self, data_folder, split, tokenizer):
        source_path = os.path.join(data_folder, f"{split}.nl")
        target_path = os.path.join(data_folder, f"{split}.sql")

        if not os.path.exists(source_path):
            raise FileNotFoundError(f"[ERROR] Missing source file: {source_path}")

        sources = load_lines(source_path)
        if split != "test" and os.path.exists(target_path):
            targets = load_lines(target_path)
        else:
            targets = [""] * len(sources)

        encoder_inputs, decoder_inputs, decoder_targets = [], [], []

        for src, tgt in zip(sources, targets):
            input_text = f"translate question to SQL: {src}"
            # input_text = f"""
            # question: {src}
            # schema: {schema_text}
            # SQL:
            # """

            enc = tokenizer.encode(input_text, truncation=True, max_length=512)
            dec = tokenizer.encode(tgt, truncation=True, max_length=512)

            # skip empty or invalid lines
            if len(enc) == 0:
                continue

            decoder_input = [tokenizer.pad_token_id] + dec[:-1] if len(dec) > 0 else [tokenizer.pad_token_id]
            decoder_target = dec if len(dec) > 0 else [tokenizer.pad_token_id]

            encoder_inputs.append(torch.tensor(enc))
            decoder_inputs.append(torch.tensor(decoder_input))
            decoder_targets.append(torch.tensor(decoder_target))
            
        return encoder_inputs, decoder_inputs, decoder_targets

        
    def __len__(self):
        return len(self.encoder_inputs)

    def __getitem__(self, idx):
        if self.split == "test":
            return self.encoder_inputs[idx]
        return self.encoder_inputs[idx], self.decoder_inputs[idx], self.decoder_targets[idx]


def normal_collate_fn(batch):
    '''
    Collation function to perform dynamic padding for training and evaluation with the
    development or validation set.

    Inputs:
        * batch (List[Any]): batch is a list of length batch_size, where each index contains what
                             the dataset __getitem__ function returns.

    Returns: To be compatible with the provided training loop, you should be returning
        * encoder_ids: The input ids of shape BxT to be fed into the T5 encoder.
        * encoder_mask: Mask of shape BxT associated with padding tokens in the encoder input
        * decoder_inputs: Decoder input ids of shape BxT' to be fed into T5 decoder.
        * decoder_targets: The target tokens with which to train the decoder (the tokens following each decoder input)
        * initial_decoder_inputs: The very first input token to be decoder (only to be used in evaluation)
    '''
    encoder_ids = [b[0] for b in batch]
    decoder_inputs = [b[1] for b in batch]
    decoder_targets = [b[2] for b in batch]

    encoder_ids = pad_sequence(encoder_ids, batch_first=True, padding_value=PAD_IDX)
    decoder_inputs = pad_sequence(decoder_inputs, batch_first=True, padding_value=PAD_IDX)
    decoder_targets = pad_sequence(decoder_targets, batch_first=True, padding_value=PAD_IDX)

    # Attention mask: 1 for real tokens, 0 for pad
    encoder_mask = (encoder_ids != PAD_IDX).long()

    # Initial decoder input = first token (used in evaluation)
    initial_decoder_inputs = decoder_inputs[:, 0].unsqueeze(1)

    return encoder_ids, encoder_mask, decoder_inputs, decoder_targets, initial_decoder_inputs


# def test_collate_fn(batch):
#     '''
#     Collation function to perform dynamic padding for inference on the test set.

#     Inputs:
#         * batch (List[Any]): batch is a list of length batch_size, where each index contains what
#                              the dataset __getitem__ function returns.

#     Recommended returns: 
#         * encoder_ids: The input ids of shape BxT to be fed into the T5 encoder.
#         * encoder_mask: Mask of shape BxT associated with padding tokens in the encoder input
#         * initial_decoder_inputs: The very first input token to be decoder (only to be used in evaluation)
#     '''
#     encoder_ids = [b for b in batch]
#     encoder_ids = pad_sequence(encoder_ids, batch_first=True, padding_value=PAD_IDX)
#     encoder_mask = (encoder_ids != PAD_IDX).long()

#     tokenizer = T5TokenizerFast.from_pretrained("google-t5/t5-small")
#     bos_token_id = tokenizer.convert_tokens_to_ids("<extra_id_0>")
#     initial_decoder_inputs = torch.tensor([[bos_token_id]]).repeat(len(batch), 1)

    # return encoder_ids, encoder_mask, initial_decoder_inputs

def test_collate_fn(batch):
    '''
    Collation function to perform dynamic padding for inference on the test set.

    Inputs:
        * batch (List[Any]): batch is a list of length batch_size, where each index contains what
                             the dataset __getitem__ function returns.

    Recommended returns: 
        * encoder_ids: The input ids of shape BxT to be fed into the T5 encoder.
        * encoder_mask: Mask of shape BxT associated with padding tokens in the encoder input
        * initial_decoder_inputs: The very first input token to be decoder (only to be used in evaluation)
    '''
    encoder_ids = [b for b in batch]
    encoder_ids = pad_sequence(encoder_ids, batch_first=True, padding_value=PAD_IDX)
    encoder_mask = (encoder_ids != PAD_IDX).long()

    tokenizer = T5TokenizerFast.from_pretrained("google-t5/t5-small")

    bos_token_id = tokenizer.pad_token_id

    initial_decoder_inputs = torch.tensor([[bos_token_id]]).repeat(len(batch), 1)

    return encoder_ids, encoder_mask, initial_decoder_inputs


def get_dataloader(batch_size, split):
    data_folder = 'data'
    dset = T5Dataset(data_folder, split)
    shuffle = split == "train"
    collate_fn = normal_collate_fn if split != "test" else test_collate_fn

    dataloader = DataLoader(dset, batch_size=batch_size, shuffle=shuffle, collate_fn=collate_fn)
    return dataloader

def load_t5_data(batch_size, test_batch_size):
    train_loader = get_dataloader(batch_size, "train")
    dev_loader = get_dataloader(test_batch_size, "dev")
    test_loader = get_dataloader(test_batch_size, "test")
    
    return train_loader, dev_loader, test_loader


def load_lines(path):
    with open(path, 'r') as f:
        lines = f.readlines()
        lines = [line.strip() for line in lines]
    return lines

def load_prompting_data(data_folder):
    train_x = load_lines(os.path.join(data_folder, "train.source"))
    train_y = load_lines(os.path.join(data_folder, "train.target"))
    dev_x = load_lines(os.path.join(data_folder, "dev.source"))
    dev_y = load_lines(os.path.join(data_folder, "dev.target"))
    test_x = load_lines(os.path.join(data_folder, "test.source"))
    return train_x, train_y, dev_x, dev_y, test_x