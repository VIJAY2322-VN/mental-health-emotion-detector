from datasets import load_dataset
from transformers import (
    DistilBertTokenizer,
    DistilBertForSequenceClassification,
    Trainer,
    TrainingArguments
)

from sklearn.metrics import accuracy_score, f1_score
import numpy as np
import json
import os
import torch

# -----------------------------
# Create folders
# -----------------------------
os.makedirs("models", exist_ok=True)
os.makedirs("reports", exist_ok=True)

# -----------------------------
# Device
# -----------------------------
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print(f"\nUsing device: {device}\n")

# -----------------------------
# Load dataset
# -----------------------------
dataset = load_dataset("dair-ai/emotion")

# Labels
labels = dataset["train"].features["label"].names
num_labels = len(labels)

print("Labels:", labels)

# -----------------------------
# Tokenizer
# -----------------------------
tokenizer = DistilBertTokenizer.from_pretrained(
    "distilbert-base-uncased"
)

# -----------------------------
# Tokenization
# -----------------------------
def tokenize(batch):

    return tokenizer(
        batch["text"],
        padding="max_length",
        truncation=True,
        max_length=128
    )

tokenized_dataset = dataset.map(
    tokenize,
    batched=True
)

# -----------------------------
# Model
# -----------------------------
model = DistilBertForSequenceClassification.from_pretrained(
    "distilbert-base-uncased",
    num_labels=num_labels
)

model.to(device)

# -----------------------------
# Metrics
# -----------------------------
def compute_metrics(eval_pred):

    logits, labels_true = eval_pred

    predictions = np.argmax(
        logits,
        axis=-1
    )

    accuracy = accuracy_score(
        labels_true,
        predictions
    )

    f1 = f1_score(
        labels_true,
        predictions,
        average="weighted"
    )

    return {
        "accuracy": accuracy,
        "f1": f1
    }

# -----------------------------
# Training settings
# -----------------------------
training_args = TrainingArguments(
    output_dir="./results",

    eval_strategy="epoch",
    save_strategy="epoch",

    learning_rate=2e-5,

    per_device_train_batch_size=4,
    per_device_eval_batch_size=4,

    num_train_epochs=1,

    logging_steps=50,

    dataloader_pin_memory=False,

    save_total_limit=1
)

# -----------------------------
# Trainer
# -----------------------------
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset["train"],
    eval_dataset=tokenized_dataset["validation"],
    compute_metrics=compute_metrics
)

# -----------------------------
# Train
# -----------------------------
print("\nStarting training...\n")

trainer.train()

# -----------------------------
# Evaluate
# -----------------------------
print("\nEvaluating...\n")

metrics = trainer.evaluate(
    tokenized_dataset["test"]
)

print(metrics)

# -----------------------------
# Save metrics
# -----------------------------
with open(
    "reports/metrics.json",
    "w"
) as f:

    json.dump(
        metrics,
        f,
        indent=4
    )

# -----------------------------
# Save model
# -----------------------------
model.save_pretrained(
    "./models/distilbert-emotion"
)

tokenizer.save_pretrained(
    "./models/distilbert-emotion"
)

print("\nModel saved successfully.")