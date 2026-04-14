import os
import sys
import torch
import torch.nn as nn
import numpy as np
import random
from tqdm import tqdm
from pathlib import Path
from sklearn.metrics import classification_report, f1_score

sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))
from transformers import (
    DistilBertForSequenceClassification,
    DistilBertTokenizer,
    get_linear_schedule_with_warmup,
)
from preprocess import get_sentiment_dataloaders

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def set_seed(seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_class_weights(train_loader, num_classes=3, device="cpu"):
    """
    Count label frequencies in the training set and return inverse-frequency
    weights as a tensor. This penalises the model more for getting the rare
    Neutral class wrong, which is the main source of F1 loss.
    """
    counts = torch.zeros(num_classes)
    for batch in train_loader:
        for lbl in batch["labels"]:
            counts[lbl.item()] += 1
    weights = counts.sum() / (num_classes * counts)
    print(f"\n⚖️  Class weights (inverse frequency): { {i: f'{w:.3f}' for i, w in enumerate(weights.tolist())} }")
    return weights.to(device)


def main():
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    csv_path = os.path.join(BASE_DIR, "data", "raw", "amazon_sentiment.csv")
    if not os.path.exists(csv_path):
        print(f"Error: {csv_path} not found. Run src/data_loader.py first.")
        return

    # ── Data ──────────────────────────────────────────────────────────────────
    # batch_size=16 on CPU: slower per epoch but more gradient updates per pass
    # and less memory pressure. On GPU you can raise this back to 32.
    batch_size = 16 if device.type == "cpu" else 32
    train_loader, val_loader = get_sentiment_dataloaders(csv_path, batch_size=batch_size)
    print(f"Train batches: {len(train_loader):,}  (~{len(train_loader)*batch_size:,} samples)")
    print(f"Val   batches: {len(val_loader):,}  (~{len(val_loader)*batch_size:,} samples)")

    # ── Model ─────────────────────────────────────────────────────────────────
    model = DistilBertForSequenceClassification.from_pretrained(
        "distilbert-base-uncased", num_labels=3
    )
    model.to(device)

    # ── Class-weighted loss ───────────────────────────────────────────────────
    # Replaces the default unweighted CrossEntropyLoss inside HuggingFace.
    # This is the single biggest lever for improving Neutral F1.
    class_weights = compute_class_weights(train_loader, device=device)
    loss_fn = nn.CrossEntropyLoss(weight=class_weights)

    # ── Optimiser — differential learning rates ───────────────────────────────
    # Lower LR on the pre-trained transformer layers, higher LR on the new
    # classification head. This stops catastrophic forgetting while letting
    # the head adapt quickly.
    no_decay = ["bias", "LayerNorm.weight"]
    optimizer_grouped_parameters = [
        # Pre-trained transformer body — small LR
        {
            "params": [
                p for n, p in model.named_parameters()
                if "classifier" not in n and "pre_classifier" not in n
                and not any(nd in n for nd in no_decay)
            ],
            "lr": 2e-5,
            "weight_decay": 0.01,
        },
        {
            "params": [
                p for n, p in model.named_parameters()
                if "classifier" not in n and "pre_classifier" not in n
                and any(nd in n for nd in no_decay)
            ],
            "lr": 2e-5,
            "weight_decay": 0.0,
        },
        # Classification head — larger LR (randomly initialised)
        {
            "params": [
                p for n, p in model.named_parameters()
                if "classifier" in n or "pre_classifier" in n
            ],
            "lr": 1e-4,
            "weight_decay": 0.01,
        },
    ]
    optimizer = torch.optim.AdamW(optimizer_grouped_parameters)

    # ── Scheduler ─────────────────────────────────────────────────────────────
    # 5 epochs instead of 3 — val loss plateaued at epoch 2 before,
    # extra epochs help with the harder neutral class.
    epochs = 5
    total_steps = len(train_loader) * epochs
    warmup_steps = int(0.06 * total_steps)   # 6 % warmup
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
    )

    # ── Gradient clipping ─────────────────────────────────────────────────────
    max_grad_norm = 1.0

    best_val_f1 = 0.0
    save_dir = os.path.join(BASE_DIR, "models", "sentiment_model")
    Path(save_dir).mkdir(parents=True, exist_ok=True)

    for epoch in range(epochs):
        # ── Training ──────────────────────────────────────────────────────────
        model.train()
        total_train_loss = 0.0

        print(f"\nEpoch {epoch+1}/{epochs}")
        for batch in tqdm(train_loader, desc="Training"):
            optimizer.zero_grad()

            input_ids      = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels         = batch["labels"].to(device)

            # Pass labels=None so HuggingFace does NOT compute its own loss.
            # We compute loss manually with class weights.
            outputs = model(input_ids, attention_mask=attention_mask)
            loss = loss_fn(outputs.logits, labels)
            total_train_loss += loss.item()

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()
            scheduler.step()

        avg_train_loss = total_train_loss / len(train_loader)

        # ── Validation ────────────────────────────────────────────────────────
        model.eval()
        total_val_loss = 0.0
        all_preds  = []
        all_labels = []

        for batch in tqdm(val_loader, desc="Validating"):
            input_ids      = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels         = batch["labels"].to(device)

            with torch.no_grad():
                outputs = model(input_ids, attention_mask=attention_mask)
                loss = loss_fn(outputs.logits, labels)
                total_val_loss += loss.item()

                preds = torch.argmax(outputs.logits, dim=1).cpu().numpy()
                all_preds.extend(preds)
                all_labels.extend(labels.cpu().numpy())

        avg_val_loss = total_val_loss / len(val_loader)
        val_acc = np.mean(np.array(all_preds) == np.array(all_labels))
        val_f1  = f1_score(all_labels, all_preds, average="macro")

        print(f"Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}")
        print(f"Val Accuracy: {val_acc:.4f} | Val Macro F1: {val_f1:.4f}")

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            print("Saving best model...")
            model.save_pretrained(save_dir)
            tokenizer = DistilBertTokenizer.from_pretrained("distilbert-base-uncased")
            tokenizer.save_pretrained(save_dir)

    print(f"\nBest Val Macro F1: {best_val_f1:.4f}")
    print("\nTraining Complete! Classification Report (Final Epoch Validation Set):")
    print(classification_report(all_labels, all_preds, target_names=["Negative", "Neutral", "Positive"]))


if __name__ == "__main__":
    main()