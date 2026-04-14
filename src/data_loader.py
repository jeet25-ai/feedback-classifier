import os
import pandas as pd
from pathlib import Path
from datasets import load_dataset

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(BASE_DIR, "data", "raw")


# ─────────────────────────────────────────────
# STAGE 1: Overall Sentiment — Yelp Reviews
# ─────────────────────────────────────────────

def download_amazon_sentiment():
    """
    Label mapping:
      0-1 (1-2 stars) → negative
      3-4 (4-5 stars) → positive
      3-star reviews are EXCLUDED — they are mixed-opinion and make
      a poor "neutral" class, causing both TF-IDF and BERT to plateau at ~0.63 F1.

    Neutral is instead sourced from 3-star reviews that contain explicit
    contrast language (but / however / although), making the class
    linguistically distinct and learnable.

    Saves a balanced 45,000-sample CSV (15k per class) to
    data/raw/amazon_sentiment.csv
    """
    output_path = os.path.join(RAW_DIR, "amazon_sentiment.csv")
    if os.path.exists(output_path):
        print(f"✅ Sentiment dataset already exists at {output_path}, skipping.")
        return

    Path(RAW_DIR).mkdir(parents=True, exist_ok=True)
    dataset = load_dataset("Yelp/yelp_review_full", split="train")
    df = dataset.to_pandas()
    print(f"✅ Loaded {len(df):,} raw reviews.")

    df = df[df["text"].str.strip().str.len() > 15].dropna()

    # --- Negative: 1-2 star reviews ---
    neg = df[df["label"].isin([0, 1])].copy()
    neg["sentiment"] = "negative"

    # --- Positive: 4-5 star reviews ---
    pos = df[df["label"].isin([3, 4])].copy()
    pos["sentiment"] = "positive"

    # --- Neutral: 3-star reviews WITH contrast language only ---
    three_star = df[df["label"] == 2].copy()
    contrast_pattern = r"\bbut\b|\bhowever\b|\balthough\b|\bthough\b|\byet\b|\bdespite\b"
    neutral = three_star[
        three_star["text"].str.contains(contrast_pattern, case=False, regex=True)
    ].copy()
    neutral["sentiment"] = "neutral"

    print(f"\n📊 Available samples before balancing:")
    print(f"   {'negative':>10}: {len(neg):,}")
    print(f"   {'neutral':>10}: {len(neutral):,}  (contrast-filtered 3-star)")
    print(f"   {'positive':>10}: {len(pos):,}")

    # Balance at 15k per class (5x more than before, neutral is the bottleneck)
    TARGET = 15000
    print(f"\n⚖️  Balancing classes ({TARGET:,} per class)...")
    balanced = []
    for label, subset in [("negative", neg), ("neutral", neutral), ("positive", pos)]:
        n = min(len(subset), TARGET)
        balanced.append(subset[["text", "sentiment"]].sample(n=n, random_state=42))
        print(f"   {label:>10}: {n:,} samples")

    final_df = pd.concat(balanced).sample(frac=1, random_state=42).reset_index(drop=True)
    final_df.to_csv(output_path, index=False)
    print(f"\n✅ Saved {len(final_df):,} balanced samples → {output_path}")


# ─────────────────────────────────────────────
# STAGE 2: ABSA — SemEval 2014 via HuggingFace
# ─────────────────────────────────────────────

def download_semeval_absa():
    """
    Downloads SemEval 2014 Task 4 ABSA data directly from HuggingFace.
    Uses two configs: restaurant + laptop reviews, combined into one CSV.
    No Kaggle, no auth, no manual steps required.
    Saves to data/raw/semeval_absa_clean.csv
    """
    output_path = os.path.join(RAW_DIR, "semeval_absa_clean.csv")
    if os.path.exists(output_path):
        print(f"✅ Cleaned ABSA dataset already exists at {output_path}, skipping.")
        return

    Path(RAW_DIR).mkdir(parents=True, exist_ok=True)

    print("📦 Loading SemEval 2014 ABSA from HuggingFace (no Kaggle needed)...")

    all_dfs = []

    # ── Config 1: Restaurant reviews ──────────────────────────────────────────
    try:
        print("   Loading restaurant split...")
        ds = load_dataset("tomaarsen/setfit-absa-semeval-restaurants", split="train")
        df_r = ds.to_pandas()
        print(f"   ✅ Restaurant: {len(df_r):,} rows | columns: {list(df_r.columns)}")
        all_dfs.append(("restaurant", df_r))
    except Exception as e:
        print(f"   ⚠️  Restaurant split failed: {e}")

    # ── Config 2: Laptop reviews ───────────────────────────────────────────────
    try:
        print("   Loading laptop split...")
        ds = load_dataset("tomaarsen/setfit-absa-semeval-laptops", split="train")
        df_l = ds.to_pandas()
        print(f"   ✅ Laptop: {len(df_l):,} rows | columns: {list(df_l.columns)}")
        all_dfs.append(("laptop", df_l))
    except Exception as e:
        print(f"   ⚠️  Laptop split failed: {e}")

    if not all_dfs:
        print("\n❌ Both HuggingFace configs failed. Trying fallback dataset...")
        _download_absa_fallback(output_path)
        return

    # ── Normalise and combine ──────────────────────────────────────────────────
    processed = []
    for domain, df in all_dfs:
        df = _normalise_absa_df(df, domain)
        if df is not None:
            processed.append(df)

    if not processed:
        print("❌ Could not normalise any ABSA data.")
        return

    combined = pd.concat(processed, ignore_index=True)

    # Drop conflict / unmapped rows
    combined = combined[~combined["polarity"].isin(["conflict", "nan"])].dropna()

    polarity_map = {"negative": 0, "neutral": 1, "positive": 2}
    combined["polarity"] = combined["polarity"].map(polarity_map)
    combined = combined.dropna(subset=["polarity"])
    combined["polarity"] = combined["polarity"].astype(int)

    combined.to_csv(output_path, index=False)

    dist = (
        combined["polarity"]
        .value_counts()
        .rename({0: "Negative", 1: "Neutral", 2: "Positive"})
        .sort_index()
    )
    print(f"\n✅ Saved {len(combined):,} ABSA samples → {output_path}")
    print(f"   Label distribution:\n{dist.to_string()}")


def _normalise_absa_df(df: pd.DataFrame, domain: str) -> pd.DataFrame | None:
    col_map = {}

    for col in df.columns:
        cl = col.lower().strip()
        if cl in ["text", "sentence", "review"] and "sentence" not in col_map:
            col_map["sentence"] = col
        if cl in ["span", "aspect", "aspect_term", "term"] and "aspect_term" not in col_map:
            col_map["aspect_term"] = col
        if cl in ["label", "polarity", "sentiment"] and "polarity" not in col_map:
            col_map["polarity"] = col

    if len(col_map) < 3:
        print(f"   ⚠️  [{domain}] Could not detect all columns. Found: {col_map}. Skipping.")
        return None

    out = df[[col_map["sentence"], col_map["aspect_term"], col_map["polarity"]]].copy()
    out.columns = ["sentence", "aspect_term", "polarity"]
    out["polarity"] = out["polarity"].astype(str).str.lower().str.strip()
    out = out.dropna()
    return out


def _download_absa_fallback(output_path: str):
    print("   Trying fallback: 'yangheng/SA-2014' dataset...")
    try:
        ds = load_dataset("yangheng/SA-2014", split="train")
        df = ds.to_pandas()
        print(f"   ✅ Fallback loaded: {len(df):,} rows | columns: {list(df.columns)}")

        df = _normalise_absa_df(df, "fallback")
        if df is None:
            raise ValueError("Column normalisation failed on fallback dataset.")

        df = df[~df["polarity"].isin(["conflict", "nan"])].dropna()
        polarity_map = {"negative": 0, "neutral": 1, "positive": 2}
        df["polarity"] = df["polarity"].map(polarity_map)
        df = df.dropna(subset=["polarity"])
        df["polarity"] = df["polarity"].astype(int)

        df.to_csv(output_path, index=False)
        print(f"✅ Fallback saved {len(df):,} ABSA samples → {output_path}")

    except Exception as e:
        print(f"❌ Fallback also failed: {e}")


def main():
    download_amazon_sentiment()
    download_semeval_absa()
    print("✅ Data pipeline complete.")

if __name__ == "__main__":
    main()