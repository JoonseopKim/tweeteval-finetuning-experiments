"""
training_utils.py
This module provides all core utilities used for fine tuning and evaluating
transformer models on the TweetEval sentiment dataset. It includes:

1. build_model()
   - loads a pretrained transformer sequence classification model

2. build_training_args()
   - creates a configured Hugging Face TrainingArguments object

3. build_trainer()
   - constructs a Trainer with model, data, tokenizer, and metrics

4. train_and_time()
   - runs training and returns total training time in seconds

5. compute_metrics()  (if present in your code)
   - computes accuracy and macro-F1 for evaluation steps

6. evaluate_model()
   - runs evaluation on the validation split and returns metrics

7. compute_conf_matrix()
   - generates a confusion matrix from model predictions

8. save_confusion_matrix()
   - saves a plotted confusion matrix as a PNG file

9. save_metrics()
   - writes metrics to JSON for later analysis

This file is the core engine for training both baseline and scaling experiments.
"""

import os
import time
import json
import numpy as np
import matplotlib.pyplot as plt
import torch
from typing import Dict, Any

from datasets import Dataset
from transformers import (
    AutoModelForSequenceClassification,
    EarlyStoppingCallback,
    TrainingArguments,
    Trainer
)
from evaluate import load as load_metric
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay


def build_model(model_name: str, num_labels: int = 3):
    """
    Loads a transformer model for sequence classification.
    """
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=num_labels
    )
    return model


def build_training_args(
    model_name: str,
    subset_size: Any,
    learning_rate: float = 2e-5,
    epochs: int = 5,
    batch_size: int = 16,
    weight_decay: float = 0.01,
    out_dir: str = "results",
):
    """
    Create TrainingArguments for a fine tuning run with consistent settings across models.
    """
    size_str = "full" if subset_size is None else str(subset_size)
    model_tag = model_name.replace("/", "-")
    output_dir = os.path.join(out_dir, f"{model_tag}_subset-{size_str}")

    args = TrainingArguments(
        output_dir=output_dir,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        learning_rate=learning_rate,
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size * 2,
        weight_decay=weight_decay,
        logging_steps=50,
        load_best_model_at_end=True,
        metric_for_best_model="eval_f1_macro",
    )
    return args



def compute_metrics(eval_pred):
    """
    Computes accuracy and macro-F1, the required metrics for TweetEval.
    """
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)

    accuracy_metric = load_metric("accuracy")
    f1_metric = load_metric("f1")

    acc = accuracy_metric.compute(predictions=preds, references=labels)["accuracy"]
    f1_macro = f1_metric.compute(predictions=preds, references=labels, average="macro")["f1"]

    return {"accuracy": acc, "f1_macro": f1_macro}


def build_trainer(model, training_args, train_ds: Dataset, eval_ds: Dataset, tokenizer):
    """
    Creates a HuggingFace Trainer for training + evaluation.
    """
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        tokenizer=tokenizer,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=1)]
    )
    return trainer


def train_and_time(trainer: Trainer):
    """
    Trains the model and records training time in seconds.
    """
    start = time.time()
    trainer.train()
    end = time.time()

    train_time = end - start
    return train_time


def evaluate_model(trainer: Trainer) -> Dict[str, float]:
    """
    Runs evaluation and returns metrics dictionary.
    """
    metrics = trainer.evaluate()
    return metrics


def compute_conf_matrix(model, tokenizer, dataset_split):
    """
    Computes confusion matrix on a split
    """
    texts = dataset_split["text"]
    labels = np.array(dataset_split["label"])

    preds = []
    for text in texts:
        enc = tokenizer(
            text, truncation=True, padding=True, return_tensors="pt"
        )
        with torch.no_grad():
            logits = model(**enc).logits
        preds.append(np.argmax(logits.numpy(), axis=-1)[0])

    preds = np.array(preds)
    cm = confusion_matrix(labels, preds)
    return cm


def save_confusion_matrix(cm, label_names, out_path: str):
    """
    Saves confusion matrix as a PNG file
    """
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=label_names)
    disp.plot(cmap="Blues")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


def save_metrics(metrics: Dict[str, float], out_path: str):
    """
    Saves metrics (accuracy, macro-F1, training time) to JSON.
    """
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(metrics, f, indent=4)