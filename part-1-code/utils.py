import datasets
from datasets import load_dataset
from transformers import AutoTokenizer
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification
from torch.optim import AdamW
from transformers import get_scheduler
import torch
from tqdm.auto import tqdm
import evaluate
import random
import argparse
from nltk.corpus import wordnet
from nltk import word_tokenize
from nltk.tokenize.treebank import TreebankWordDetokenizer
import re
import string
random.seed(0)

# -------------------------
# Helpers for Q2 transform
# -------------------------


_PUNCT_SET = set(string.punctuation)
_ALPHA = re.compile(r"^[A-Za-z]+$")

def _tokenize_preserve_punct(text: str):
    """
    Split text into tokens while preserving punctuation as separate tokens.
    """
    return re.findall(r"\w+|[^\w\s]", text, flags=re.UNICODE)

def _detokenize(tokens):
    """
    Simple detokenizer: attach punctuation to previous token,
    space-separate other tokens.
    """
    out = []
    for tok in tokens:
        if tok in _PUNCT_SET:
            if out:
                out[-1] = out[-1] + tok
            else:
                out.append(tok)
        else:
            out.append(tok if not out else " " + tok)
    return "".join(out)

def _get_synonym(word: str) -> str:
    """
    Get a single-word synonym different from the original; fallback to original if none.
    """
    w_lower = word.lower()
    cand = set()
    for syn in wordnet.synsets(w_lower):
        for lemma in syn.lemmas():
            name = lemma.name().replace("_", " ")
            if name.lower() != w_lower and " " not in name and _ALPHA.match(name):
                cand.add(name)
    if not cand:
        return word
    replacement = random.choice(list(cand))
    if word[0].isupper():
        replacement = replacement.capitalize()
    return replacement

def _introduce_typo(word: str) -> str:
    """
    Small typo: swap/delete/insert one character.
    """
    if len(word) < 3 or not _ALPHA.match(word):
        return word
    typo_type = random.choice(("swap", "delete", "insert"))
    letters = list(word)
    if typo_type == "swap" and len(letters) >= 2:
        i = random.randint(0, len(letters) - 2)
        letters[i], letters[i + 1] = letters[i + 1], letters[i]
    elif typo_type == "delete":
        i = random.randint(0, len(letters) - 1)
        del letters[i]
    else:  # insert
        i = random.randint(0, len(letters))
        letters.insert(i, random.choice("abcdefghijklmnopqrstuvwxyz"))
    return "".join(letters)

def example_transform(example):
    example["text"] = example["text"].lower()
    return example


### Rough guidelines --- typos
# For typos, you can try to simulate nearest keys on the QWERTY keyboard for some of the letter (e.g. vowels)
# You can randomly select each word with some fixed probability, and replace random letters in that word with one of the
# nearest keys on the keyboard. You can vary the random probablity or which letters to use to achieve the desired accuracy.


### Rough guidelines --- synonym replacement
# For synonyms, use can rely on wordnet (already imported here). Wordnet (https://www.nltk.org/howto/wordnet.html) includes
# something called synsets (which stands for synonymous words) and for each of them, lemmas() should give you a possible synonym word.
# You can randomly select each word with some fixed probability to replace by a synonym.


def custom_transform(example):
    ################################
    ##### YOUR CODE BEGINGS HERE ###

    # Design and implement the transformation as mentioned in pdf
    # You are free to implement any transformation but the comments at the top roughly describe
    # how you could implement two of them --- synonym replacement and typos.

    # You should update example["text"] using your transformation

    p_synonym = 0.5       # 50% chance to replace by synonym
    p_typo = 0.25           # 20% chance to make a typo
    max_syn_replacements = 6

    text = example["text"]
    tokens = _tokenize_preserve_punct(text)

    cand_idx = [i for i, t in enumerate(tokens) if _ALPHA.match(t) and len(t) > 3]

    # Random synonym replacements
    synonym_targets = [i for i in cand_idx if random.random() < p_synonym]
    random.shuffle(synonym_targets)
    synonym_targets = synonym_targets[:max_syn_replacements]

    new_tokens = tokens[:]
    for i in synonym_targets:
        new_tokens[i] = _get_synonym(new_tokens[i])

    # Typos
    for i, t in enumerate(new_tokens):
        if _ALPHA.match(t) and random.random() < p_typo:
            new_tokens[i] = _introduce_typo(t)

    example["text"] = _detokenize(new_tokens)
    ##### YOUR CODE ENDS HERE ######

    return example
