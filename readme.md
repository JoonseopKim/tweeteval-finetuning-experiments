# Twitter Sentiment Classification with Transformer Models

This repository compares **Twitter-RoBERTa** and **DistilBERT** on the TweetEval sentiment dataset.
The project examines how performance scales with training data size and evaluates final models on the full dataset.

## Files

### `data_loader.py`
Loads and tokenizes the TweetEval sentiment dataset.
Handles model-specific tokenizers and optional subsampling.

### `training_utils.py`
Shared utilities for training and evaluation.
Builds models, training arguments, trainers, metrics, and confusion matrices.

### `scaling_experiment.py`
Runs the scaling study by training both models on subsets (1k–20k).
Saves validation metrics and training times.

### `full_training.py`
Trains both models on the full dataset.
Evaluates on validation and test splits and saves confusion matrices.

### `results_analysis.ipynb`
Notebook for plotting scaling curves, inspecting metrics, and generating figures for the report.

---
