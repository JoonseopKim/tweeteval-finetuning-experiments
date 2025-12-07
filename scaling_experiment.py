"""
scaling_experiment.py

For each model (Twitter-RoBERTa, DistilBERT):
    For each subset size:
        1. Load + tokenize + subsample data
        2. Build model + training arguments
        3. Train model + record training time
        4. Evaluate performance
        5. Save metrics (accuracy, macro-F1, training time)

Results are stored in: results/scaling/

This script does NOT train full models for confusion matrices.
That is done in full_training.py.
"""

import os
from data_loader import get_prepared_dataset
from training_utils import (
    build_model,
    build_training_args,
    build_trainer,
    train_and_time,
    evaluate_model,
    save_metrics,
)


MODELS = ["cardiffnlp/twitter-roberta-base", "distilbert-base-uncased"]

SUBSET_SIZES = [1000, 2500, 5000, 10000, 20000, None]

RESULTS_DIR = "results/scaling"


def run_single_experiment(model_name: str, subset_size):
    """
    Runs one experiment: loads data, trains, evaluates, saves results.
    """
    size_str = "full" if subset_size is None else str(subset_size)
    print(f"MODEL = {model_name} | SUBSET = {size_str}")

    # Load and Prepare Dataset
    tokenized, tokenizer = get_prepared_dataset(model_name=model_name)

    train_ds = tokenized["train"]
    valid_ds = tokenized["validation"]

    # Build model + training args
    model = build_model(model_name)

    args = build_training_args(
        model_name=model_name,
        subset_size=subset_size,
        learning_rate=2e-5,
        epochs=5,
        batch_size=16,
        out_dir="results",
    )

    trainer = build_trainer(
        model=model,
        training_args=args,
        train_ds=train_ds,
        eval_ds=valid_ds,
        tokenizer=tokenizer
    )

    # Train + record time
    train_time = train_and_time(trainer)
    print(f"Training time: {train_time:.2f} seconds")

    # Evaluate
    metrics = evaluate_model(trainer)
    metrics["train_time_sec"] = train_time
    print("Metrics:", metrics)

    # Save metrics
    model_tag = model_name.replace("/", "-")
    out_folder = os.path.join(RESULTS_DIR, model_tag)
    os.makedirs(out_folder, exist_ok=True)

    size_str = "full" if subset_size is None else str(subset_size)
    out_path = os.path.join(out_folder, f"subset-{size_str}.json")

    save_metrics(metrics, out_path)
    print(f"Saved metrics → {out_path}")

if __name__ == "__main__":
    print("Starting scaling experiment...")

    for model_name in MODELS:
        for subset_size in SUBSET_SIZES:
            run_single_experiment(model_name, subset_size)

    print("\nALL SCALING EXPERIMENTS COMPLETE.\n")