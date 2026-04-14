import os
import joblib
import pandas as pd
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, f1_score

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def main():
    print("Training Baseline Model (TF-IDF + Logistic Regression)....")
    csv_path = os.path.join(BASE_DIR, "data", "raw", "amazon_sentiment.csv")
    if not os.path.exists(csv_path):
        print(f"Error: {csv_path} not found. Run src/data_loader.py first.")
        return

    df = pd.read_csv(csv_path).dropna()

    label_map = {"negative": 0, "neutral": 1, "positive": 2}
    if 'sentiment' in df.columns:
        df['label'] = df['sentiment'].apply(lambda x: label_map.get(str(x).lower(), -1))
        df = df[df['label'] != -1]
    else:
        col = 'label' if 'label' in df.columns else 'sentiment'
        df['label'] = df[col]

    print(f"\n📊 Dataset size: {len(df):,} samples")
    print(f"   Label distribution:\n{df['label'].value_counts().sort_index().to_string()}\n")

    texts = df['text'].values
    labels = df['label'].values

    X_train, X_test, y_train, y_test = train_test_split(
        texts, labels, test_size=0.2, random_state=42, stratify=labels
    )

    # Increased max_features and added char n-grams for better neutral coverage
    pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(
            max_features=30000,       # was 10000 — more vocabulary headroom
            ngram_range=(1, 3),       # was (1,2) — trigrams catch more phrases
            sublinear_tf=True,        # log-scale TF dampens common terms
            min_df=2,
        )),
        ('clf', LogisticRegression(
            max_iter=1000,
            class_weight='balanced',
            C=0.5,                    # slightly stronger regularisation
            solver='saga',            # faster for large feature spaces
        ))
    ])

    pipeline.fit(X_train, y_train)
    preds = pipeline.predict(X_test)

    print("\nBaseline Classification Report on Test Split:")
    print(classification_report(y_test, preds, target_names=["Negative", "Neutral", "Positive"]))

    baseline_f1 = f1_score(y_test, preds, average="macro")

    save_dir = os.path.join(BASE_DIR, "models")
    Path(save_dir).mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, os.path.join(save_dir, "baseline_model.pkl"))
    print("Baseline model saved to models/baseline_model.pkl")

    print("\n--- DISTILBERT IS EXPECTED TO BE BETTER ---")
    print(f"Baseline Macro F1: {baseline_f1:.4f}")
    print("Once DistilBERT is trained, evaluate.py will show the full comparison.")

if __name__ == "__main__":
    main()