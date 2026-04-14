import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from transformers import DistilBertTokenizer

SENTIMENT_LABELS = {0: "Negative", 1: "Neutral", 2: "Positive"}
ABSA_LABELS = {0: "Negative", 1: "Neutral", 2: "Positive"}

class SentimentDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length=128):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
        
    def __len__(self):
        return len(self.texts)
        
    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = self.labels[idx]
        
        encoding = self.tokenizer(
            text,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )
        
        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "labels": torch.tensor(label, dtype=torch.long)
        }

class ABSADataset(Dataset):
    def __init__(self, sentences, aspects, labels, tokenizer, max_length=128):
        self.sentences = sentences
        self.aspects = aspects
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
        
    def __len__(self):
        return len(self.sentences)
        
    def __getitem__(self, idx):
        sentence = str(self.sentences[idx])
        aspect = str(self.aspects[idx])
        label = self.labels[idx]
        
        # [CLS] sentence [SEP] aspect [SEP]
        text = f"{sentence} [SEP] {aspect}"
        
        encoding = self.tokenizer(
            text,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )
        
        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "labels": torch.tensor(label, dtype=torch.long)
        }

def get_sentiment_dataloaders(csv_path, batch_size=32, test_size=0.2):
    df = pd.read_csv(csv_path).dropna()
    
    label_map = {"negative": 0, "neutral": 1, "positive": 2}
    if 'sentiment' in df.columns and str(df['sentiment'].iloc[0]).lower() in label_map:
        df['label'] = df['sentiment'].apply(lambda x: label_map[str(x).lower()] if str(x).lower() in label_map else -1)
        df = df[df['label'] != -1]
    else:
        col = 'label' if 'label' in df.columns else 'sentiment'
        df['label'] = df[col]
        
    texts = df['text'].values
    labels = df['label'].values
    
    train_texts, val_texts, train_labels, val_labels = train_test_split(
        texts, labels, test_size=test_size, random_state=42, stratify=labels
    )
    
    tokenizer = DistilBertTokenizer.from_pretrained("distilbert-base-uncased")
    
    train_dataset = SentimentDataset(train_texts, train_labels, tokenizer)
    val_dataset = SentimentDataset(val_texts, val_labels, tokenizer)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size)
    
    return train_loader, val_loader

def get_absa_dataloaders(csv_path, batch_size=32, test_size=0.2):
    df = pd.read_csv(csv_path).dropna()
    
    sentences = df['sentence'].values
    aspects = df['aspect_term'].values
    labels = df['polarity'].values
    
    train_sent, val_sent, train_asp, val_asp, train_lab, val_lab = train_test_split(
        sentences, aspects, labels, test_size=test_size, random_state=42, stratify=labels
    )
    
    tokenizer = DistilBertTokenizer.from_pretrained("distilbert-base-uncased")
    
    train_dataset = ABSADataset(train_sent, train_asp, train_lab, tokenizer)
    val_dataset = ABSADataset(val_sent, val_asp, val_lab, tokenizer)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size)
    
    return train_loader, val_loader

if __name__ == "__main__":
    print("Preprocess module. Use get_sentiment_dataloaders and get_absa_dataloaders to load data.")
