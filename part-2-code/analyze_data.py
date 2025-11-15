import os
from collections import Counter
import numpy as np
from transformers import T5Tokenizer
from nltk.tokenize import word_tokenize
from load_data import load_lines

# ===== Step 1: Load raw data =====
train_questions = load_lines(os.path.join("data", "train.nl"))
train_sqls = load_lines(os.path.join("data", "train.sql"))
dev_questions = load_lines(os.path.join("data", "dev.nl"))
dev_sqls = load_lines(os.path.join("data", "dev.sql"))

# ===== Step 2: Compute raw text statistics (before preprocessing) =====
def compute_vocab_and_length(texts):
    tokenized = [word_tokenize(t.lower()) for t in texts]
    lengths = [len(toks) for toks in tokenized]
    vocab = Counter([tok for toks in tokenized for tok in toks])
    return np.mean(lengths), len(vocab)

train_nl_len, train_nl_vocab = compute_vocab_and_length(train_questions)
dev_nl_len, dev_nl_vocab = compute_vocab_and_length(dev_questions)
train_sql_len, train_sql_vocab = compute_vocab_and_length(train_sqls)
dev_sql_len, dev_sql_vocab = compute_vocab_and_length(dev_sqls)

print("=== Table 1: Before Preprocessing ===")
print(f"Train examples: {len(train_questions)} | Dev examples: {len(dev_questions)}")
print(f"Mean NL length (train/dev): {train_nl_len:.2f} / {dev_nl_len:.2f}")
print(f"Mean SQL length (train/dev): {train_sql_len:.2f} / {dev_sql_len:.2f}")
print(f"NL vocab size (train/dev): {train_nl_vocab} / {dev_nl_vocab}")
print(f"SQL vocab size (train/dev): {train_sql_vocab} / {dev_sql_vocab}\n")

# ===== Step 3: Compute tokenized statistics (after preprocessing) =====
tokenizer = T5Tokenizer.from_pretrained("google-t5/t5-small")

train_nl_tok = [tokenizer.encode(t) for t in train_questions]
dev_nl_tok = [tokenizer.encode(t) for t in dev_questions]
train_sql_tok = [tokenizer.encode(t) for t in train_sqls]
dev_sql_tok = [tokenizer.encode(t) for t in dev_sqls]

mean_train_nl = np.mean([len(x) for x in train_nl_tok])
mean_dev_nl = np.mean([len(x) for x in dev_nl_tok])
mean_train_sql = np.mean([len(x) for x in train_sql_tok])
mean_dev_sql = np.mean([len(x) for x in dev_sql_tok])

print("=== Table 2: After Preprocessing (T5 tokenizer) ===")
print("Model: t5-small")
print(f"Mean tokenized NL length (train/dev): {mean_train_nl:.2f} / {mean_dev_nl:.2f}")
print(f"Mean tokenized SQL length (train/dev): {mean_train_sql:.2f} / {mean_dev_sql:.2f}")
print(f"Tokenizer vocab size: {tokenizer.vocab_size}")
