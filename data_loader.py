"""
data_loader.py
This module loads the TweetEval sentiment dataset and provides:

1. tokenize_dataset()
   - tokenizes with the correct tokenizer for each model

2. subsample_dataset()
   - downsample training set for scaling experiments

3. get_prepared_dataset()
   - one-call function returning a fully tokenized dataset
"""

from datasets import load_dataset
from transformers import AutoTokenizer
from typing import Optional

def tokenize_dataset(dataset, tokenizer):
    """
    Tokenizes the dataset using a model-specific tokenizer
    """
    def encode_batch(batch):
        return tokenizer(batch["text"],truncation=True,padding=False)

    tokenized = dataset.map(encode_batch, batched=True)
    return tokenized


def subsample_dataset(dataset, subset_size: Optional[int] = None, seed: int = 42):
    """
    Returns a subset of the training dataset for scaling experiments
    """
    if subset_size is None:
        return dataset

    full_train = dataset["train"]
    n = len(full_train)

    if subset_size >= n:
        return dataset

    shuffled = full_train.shuffle(seed=seed)
    subset = shuffled.select(range(subset_size))

    new_dataset = dataset.copy()
    new_dataset["train"] = subset
    return new_dataset


def get_prepared_dataset(model_name: str, subset_size: Optional[int] = None, seed: int = 42):
    """
    Full preparation pipeline:
        1. Load raw TweetEval dataset
        2. Load tokenizer for model
        3. Tokenize all splits
        4. Subsample train split if needed
    """

    dataset = load_dataset("tweet_eval", "sentiment")
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    tokenized = tokenize_dataset(dataset, tokenizer)
    tokenized = subsample_dataset(tokenized, subset_size=subset_size, seed=seed)
    return tokenized, tokenizer


if __name__ == "__main__":
    print("\nTokenizing with Twitter-RoBERTa...")
    tokenized, tok = get_prepared_dataset("cardiffnlp/twitter-roberta-base", subset_size=1000)
    print(tokenized)
    print("Sample tokenized input:", tokenized["train"][0])
