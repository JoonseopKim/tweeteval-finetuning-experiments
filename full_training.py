"""
full_training.py

This script trains BOTH MODELS on the FULL TweetEval dataset:

    1. cardiffnlp/twitter-roberta-base
    2. distilbert-base-uncased

It evaluates each model on:
    - Validation set (HF default)
    - Test set (for confusion matrix)

Outputs saved:
    results/full_training/<model>_metrics.json
    results/full_training/<model>_confusion_matrix.png

This script produces the final results needed for:
    - Confusion matrices
    - Final comparison between the two models
"""

import os
import torch
import numpy as np

from data_loader import get_prepared_dataset
from sklearn.metrics import f1_score
from training_utils import (
    build_model,
    build_training_args,
    build_trainer,
    train_and_time,
    evaluate_model,
    compute_conf_matrix,
    save_confusion_matrix,
    save_metrics,
)

MODELS = [
    "cardiffnlp/twitter-roberta-base",
    "distilbert-base-uncased",
]

RESULTS_DIR = "results/full_training"


def evaluate_on_test(model, tokenizer, tokenized_dataset):
    """
    Evaluates the model on the test split
    Returns confusion matrix + accuracy/macro-F1
    """
    device = torch.device("cpu")
    model = model.to(device)

    test_split = tokenized_dataset["test"]

    cm = compute_conf_matrix(
        model=model,
        tokenizer=tokenizer,
        dataset_split=test_split
    )

    labels = np.array(test_split["label"])
    preds = []

    for text in test_split["text"]:
        enc = tokenizer(text,truncation=True,padding=True,return_tensors="pt").to(device)

        with torch.no_grad():
            logits = model(**enc).logits

        preds.append(int(torch.argmax(logits, dim=-1).item()))

    preds = np.array(preds)

    accuracy = (preds == labels).mean()
    macro_f1 = f1_score(labels, preds, average="macro")

    return cm, {"test_accuracy": accuracy, "test_f1_macro": macro_f1}



def run_full_training(model_name: str):
    print(f"TRAINING FULL MODEL: {model_name}")

    # Load + tokenize full dataset
    tokenized, tokenizer = get_prepared_dataset(model_name=model_name)

    train_ds = tokenized["train"]
    valid_ds = tokenized["validation"]

    # Build model + args + trainer
    model = build_model(model_name)

    args = build_training_args(
        model_name=model_name,
        subset_size=None,
        learning_rate=2e-5,
        epochs=5,
        batch_size=16,
        weight_decay=0.01,
        out_dir="results"
    )

    trainer = build_trainer(
        model=model,
        training_args=args,
        train_ds=train_ds,
        eval_ds=valid_ds,
        tokenizer=tokenizer
    )

    # Train and Record Time
    train_time = train_and_time(trainer)
    print(f"Training time: {train_time:.2f} sec")

    # Validation Metrics
    val_metrics = evaluate_model(trainer)
    val_metrics["train_time_sec"] = train_time
    print("Validation Metrics:", val_metrics)

    # Test metrics + Confusion Matrix
    cm, test_metrics = evaluate_on_test(model, tokenizer, tokenized)
    print("Test Metrics:", test_metrics)

    # Save Metrics
    all_metrics = {}
    all_metrics.update(val_metrics)
    all_metrics.update(test_metrics)
    model_tag = model_name.replace("/", "-")
    os.makedirs(RESULTS_DIR, exist_ok=True)

    json_path = os.path.join(
        RESULTS_DIR, f"{model_tag}_metrics.json"
    )
    save_metrics(all_metrics, json_path)
    print(f"Saved metrics → {json_path}")


    label_names = tokenized["train"].features["label"].names
    png_path = os.path.join(
        RESULTS_DIR, f"{model_tag}_confusion_matrix.png"
    )

    save_confusion_matrix(cm, label_names, png_path)
    print(f"Saved confusion matrix → {png_path}")


if __name__ == "__main__":
    print("Running FULL training for both models...\n")

    for model_name in MODELS:
        run_full_training(model_name)

    print("\nALL FULL TRAINING COMPLETE.\n")
