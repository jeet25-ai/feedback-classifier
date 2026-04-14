import os
import joblib
import torch
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from transformers import DistilBertForSequenceClassification, DistilBertTokenizer
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import sys
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))
from preprocess import SentimentDataset, ABSADataset

def plot_confusion_matrix(cm, class_names, save_path, title):
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.title(title)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

def evaluate_model(model, dataloader, device):
    model.eval()
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            
            outputs = model(input_ids, attention_mask=attention_mask)
            preds = torch.argmax(outputs.logits, dim=1).cpu().numpy()
            
            all_preds.extend(preds)
            all_labels.extend(labels.cpu().numpy())
            
    return np.array(all_labels), np.array(all_preds)

def main():
    print("Evaluating models...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    processed_dir = os.path.join(BASE_DIR, "data", "processed")
    Path(processed_dir).mkdir(parents=True, exist_ok=True)
    
    # Load Baseline
    baseline_path = os.path.join(BASE_DIR, "models", "baseline_model.pkl")
    amazon_csv = os.path.join(BASE_DIR, "data", "raw", "amazon_sentiment.csv")
    baseline_metrics = {"macro_f1": 0.0}
    label_map = {"negative": 0, "neutral": 1, "positive": 2}
    
    if os.path.exists(baseline_path) and os.path.exists(amazon_csv):
        baseline_pipeline = joblib.load(baseline_path)
        amazon_df = pd.read_csv(amazon_csv).dropna()
        amazon_df['label'] = amazon_df['sentiment'].apply(lambda x: label_map.get(str(x).lower(), -1))
        amazon_df = amazon_df[amazon_df['label'] != -1]
        _, X_test, _, y_test = train_test_split(amazon_df['text'].values, amazon_df['label'].values, test_size=0.2, random_state=42, stratify=amazon_df['label'].values)
        baseline_preds = baseline_pipeline.predict(X_test)
        baseline_metrics["macro_f1"] = f1_score(y_test, baseline_preds, average="macro")
    
    class_names = ["Negative", "Neutral", "Positive"]
    
    # Evaluate Sentiment DistilBERT
    sentiment_f1 = 0.0
    sentiment_model_dir = os.path.join(BASE_DIR, "models", "sentiment_model")
    if os.path.exists(sentiment_model_dir) and os.path.exists(amazon_csv):
        print("Evaluating DistilBERT Sentiment Model...")
        tokenizer = DistilBertTokenizer.from_pretrained(sentiment_model_dir)
        model = DistilBertForSequenceClassification.from_pretrained(sentiment_model_dir).to(device)
        
        amazon_df = pd.read_csv(amazon_csv).dropna()
        amazon_df['label'] = amazon_df['sentiment'].apply(lambda x: label_map.get(str(x).lower(), -1))
        amazon_df = amazon_df[amazon_df['label'] != -1]
        _, X_test, _, y_test = train_test_split(amazon_df['text'].values, amazon_df['label'].values, test_size=0.2, random_state=42, stratify=amazon_df['label'].values)
        
        test_dataset = SentimentDataset(X_test, y_test, tokenizer)
        test_loader = DataLoader(test_dataset, batch_size=32)
        
        y_true, y_pred = evaluate_model(model, test_loader, device)
        sentiment_f1 = f1_score(y_true, y_pred, average="macro")
        
        print("\nDistilBERT Sentiment Classification Report:")
        print(classification_report(y_true, y_pred, target_names=class_names))
        
        cm = confusion_matrix(y_true, y_pred)
        plot_path = os.path.join(processed_dir, "sentiment_confusion_matrix.png")
        plot_confusion_matrix(cm, class_names, plot_path, "Sentiment Confusion Matrix")
    
    # Evaluate ABSA DistilBERT
    absa_model_dir = os.path.join(BASE_DIR, "models", "absa_model")
    absa_csv = os.path.join(BASE_DIR, "data", "raw", "semeval_absa_clean.csv")
    if os.path.exists(absa_model_dir) and os.path.exists(absa_csv):
        print("Evaluating DistilBERT ABSA Model...")
        tokenizer = DistilBertTokenizer.from_pretrained(absa_model_dir)
        model = DistilBertForSequenceClassification.from_pretrained(absa_model_dir).to(device)
        
        absa_df = pd.read_csv(absa_csv).dropna()
        train_s, X_test_s, train_a, X_test_a, train_y, y_test = train_test_split(
            absa_df['sentence'].values, absa_df['aspect_term'].values, absa_df['polarity'].values, 
            test_size=0.2, random_state=42, stratify=absa_df['polarity'].values
        )
        
        test_dataset = ABSADataset(X_test_s, X_test_a, y_test, tokenizer)
        test_loader = DataLoader(test_dataset, batch_size=32)
        
        y_true, y_pred = evaluate_model(model, test_loader, device)
        
        print("\nDistilBERT ABSA Classification Report:")
        print(classification_report(y_true, y_pred, target_names=class_names))
        
        cm = confusion_matrix(y_true, y_pred)
        plot_path = os.path.join(processed_dir, "absa_confusion_matrix.png")
        plot_confusion_matrix(cm, class_names, plot_path, "ABSA Confusion Matrix")
        
    print("\n" + "="*50)
    print("FINAL COMPARISON: BASELINE vs DISTILBERT")
    print("="*50)
    print(f"Baseline (TF-IDF + LR) Macro F1:  {baseline_metrics['macro_f1']:.4f}")
    if sentiment_f1 > 0:
        print(f"DistilBERT Sentiment Macro F1:    {sentiment_f1:.4f}")
    print("="*50)

if __name__ == "__main__":
    main()
