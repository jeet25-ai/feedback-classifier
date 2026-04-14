import os
import torch
import torch.nn.functional as F
import spacy
from transformers import DistilBertForSequenceClassification, DistilBertTokenizer

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Load spaCy once at module level
try:
    nlp = spacy.load("en_core_web_sm")
except OSError:
    raise OSError(
        "spaCy model not found. Run: python -m spacy download en_core_web_sm"
    )

# ── Stopwords to never show as aspects ────────────────────────────────────────
NOISE_WORDS = {
    "day", "days", "week", "weeks", "month", "months", "year", "time",
    "times", "way", "lot", "bit", "kind", "sort", "thing", "things",
    "one", "two", "three", "part", "parts", "place", "point", "use",
    "it", "this", "that", "i", "we", "they", "he", "she",
}

# ── Compound aspect groups — if multiple detected, keep only the best one ─────
# e.g. "battery" and "battery life" → keep "battery life"
# e.g. "delivery" and "time" (from "on time") → keep only "delivery"
ASPECT_GROUPS = [
    {"battery life", "battery"},
    {"delivery time", "delivery", "shipping time", "shipping"},
    {"customer service", "service", "staff"},
    {"product quality", "quality", "product"},
    {"battery life", "life"},           # "life" alone is noise when battery present
    {"delivery", "time"},               # "time" alone is noise when delivery present
    {"packaging", "package"},
    {"price", "value", "cost"},
    {"design", "look", "appearance"},
    {"performance", "speed"},
]


def _pick_best_from_group(detected: list[str], group: set[str]) -> str | None:
    """From a group of related aspects, return the most descriptive one found."""
    found_in_group = [a for a in detected if a in group]
    if len(found_in_group) <= 1:
        return None  # no conflict, nothing to do
    # Prefer multi-word aspects, then longer single words
    found_in_group.sort(key=lambda x: (len(x.split()), len(x)), reverse=True)
    return found_in_group[0]  # best one to keep


def deduplicate_aspects(aspects: list[str]) -> list[str]:
    """
    Remove redundant aspects:
      1. If a shorter aspect is a substring of a longer one, remove the shorter.
         e.g. "battery" removed if "battery life" is present.
      2. Apply ASPECT_GROUPS — keep only the most descriptive term per group.
      3. Remove pure noise words.
    """
    # Step 1 — remove substrings
    filtered = []
    for asp in aspects:
        # keep asp only if no other aspect contains it as a substring
        is_substring = any(
            asp != other and asp in other
            for other in aspects
        )
        if not is_substring:
            filtered.append(asp)

    # Step 2 — group deduplication
    to_remove = set()
    for group in ASPECT_GROUPS:
        best = _pick_best_from_group(filtered, group)
        if best is not None:
            for a in filtered:
                if a in group and a != best:
                    to_remove.add(a)

    filtered = [a for a in filtered if a not in to_remove]

    # Step 3 — remove noise words
    filtered = [a for a in filtered if a not in NOISE_WORDS]

    return filtered


class SentimentPipeline:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.sentiment_model     = None
        self.sentiment_tokenizer = None
        self.absa_model          = None
        self.absa_tokenizer      = None

        self.LABELS = {0: "Negative", 1: "Neutral", 2: "Positive"}

        # Fallback keyword list — only used if spaCy finds nothing
        self.PREDEFINED_ASPECTS = [
            "delivery", "shipping", "price", "value", "quality",
            "packaging", "customer service", "design", "performance",
            "battery", "food", "taste", "service", "ambience",
            "portion", "staff", "cleanliness", "speed", "support",
        ]

    # ── Model loaders ──────────────────────────────────────────────────────────

    def _load_sentiment(self):
        m_dir = os.path.join(BASE_DIR, "models", "sentiment_model")
        if not os.path.exists(m_dir):
            raise FileNotFoundError(f"{m_dir} not found. Train model first.")
        if self.sentiment_model is None:
            self.sentiment_tokenizer = DistilBertTokenizer.from_pretrained(m_dir)
            self.sentiment_model = (
                DistilBertForSequenceClassification
                .from_pretrained(m_dir)
                .to(self.device)
            )
            self.sentiment_model.eval()

    def _load_absa(self):
        m_dir = os.path.join(BASE_DIR, "models", "absa_model")
        if not os.path.exists(m_dir):
            raise FileNotFoundError(f"{m_dir} not found. Train model first.")
        if self.absa_model is None:
            self.absa_tokenizer = DistilBertTokenizer.from_pretrained(m_dir)
            self.absa_model = (
                DistilBertForSequenceClassification
                .from_pretrained(m_dir)
                .to(self.device)
            )
            self.absa_model.eval()

    # ── Aspect extraction ──────────────────────────────────────────────────────

    def extract_aspects(self, text: str) -> list[str]:
        """
        Extract meaningful aspects from review text.

        Strategy:
          1. Prefer full noun chunks (e.g. 'battery life', 'customer service')
          2. Add standalone nouns only if not already covered by a chunk
          3. Deduplicate overlapping / redundant terms
          4. Remove noise words (time, day, one, etc.)
          5. Fallback to predefined keyword matching if nothing found
        """
        doc = nlp(text)

        seen       = set()
        raw_aspects = []

        # Pass 1 — noun chunks (most informative, captures multi-word aspects)
        for chunk in doc.noun_chunks:
            # Remove determiners from the start (the, a, an, this, that)
            while chunk and chunk[0].pos_ in ("DET", "PRON"):
                chunk = chunk[1:]
            if not chunk:
                continue

            phrase = chunk.text.lower().strip()
            root   = chunk.root.text.lower().strip()

            # Skip very short or stop-word-only chunks
            if len(phrase) < 3 or chunk.root.is_stop:
                continue

            if phrase not in seen:
                seen.add(phrase)
                raw_aspects.append(phrase)

            # Also register root so substring check works correctly
            seen.add(root)

        # Pass 2 — standalone nouns not already inside a chunk
        chunk_tokens = {
            token.text.lower()
            for chunk in doc.noun_chunks
            for token in chunk
        }
        for token in doc:
            word = token.text.lower().strip()
            if (
                token.pos_ == "NOUN"
                and len(word) > 2
                and not token.is_stop
                and word not in seen
                and word not in chunk_tokens
            ):
                seen.add(word)
                raw_aspects.append(word)

        # Deduplicate and clean
        clean = deduplicate_aspects(raw_aspects)

        # Fallback — keyword matching if nothing survived
        if not clean:
            clean = [
                asp for asp in self.PREDEFINED_ASPECTS
                if asp.lower() in text.lower()
            ]

        return clean

    # ── Prediction methods ─────────────────────────────────────────────────────

    def predict_overall_sentiment(self, text: str) -> dict:
        self._load_sentiment()
        inputs = self.sentiment_tokenizer(
            text, return_tensors="pt", truncation=True, max_length=128
        ).to(self.device)

        with torch.no_grad():
            outputs = self.sentiment_model(**inputs)
            scores  = F.softmax(outputs.logits, dim=1).squeeze(0).cpu().numpy()

        pred_idx = int(outputs.logits.argmax(dim=1).item())
        return {
            "label":      self.LABELS[pred_idx],
            "confidence": float(scores[pred_idx]),
            "all_scores": {self.LABELS[i]: float(scores[i]) for i in range(3)},
        }

    def predict_aspect_sentiment(self, sentence: str, aspect: str) -> dict:
        self._load_absa()
        text   = f"{sentence} [SEP] {aspect}"
        inputs = self.absa_tokenizer(
            text, return_tensors="pt", truncation=True, max_length=128
        ).to(self.device)

        with torch.no_grad():
            outputs = self.absa_model(**inputs)
            scores  = F.softmax(outputs.logits, dim=1).squeeze(0).cpu().numpy()

        pred_idx = int(outputs.logits.argmax(dim=1).item())
        return {
            "aspect":     aspect.capitalize(),
            "label":      self.LABELS[pred_idx],
            "confidence": float(scores[pred_idx]),
        }

    def predict_all(self, text: str) -> dict:
        try:
            overall = self.predict_overall_sentiment(text)
        except Exception as e:
            overall = {"label": "Unknown", "error": str(e)}

        aspects_found = self.extract_aspects(text)

        aspect_results = []
        for aspect in aspects_found:
            try:
                res = self.predict_aspect_sentiment(text, aspect)
                aspect_results.append(res)
            except Exception:
                pass

        return {
            "overall": overall,
            "aspects": aspect_results,
        }


# ── Module-level singleton ─────────────────────────────────────────────────────
pipeline_instance = SentimentPipeline()


def predict_all(text: str) -> dict:
    return pipeline_instance.predict_all(text)


# ── Demo ───────────────────────────────────────────────────────────────────────
def demo():
    print("Running Inference Demo...\n")
    reviews = [
        "The food was good.",
        "The battery life on this laptop is terrible.",
        "Delivery was super fast and on time.",
        "The packaging was beautiful and delivery was on time, but the battery died after one day.",
        "The shipping was terrible but the product looks great and the price is fair.",
        "Worst customer service ever. Product broke in 2 days.",
    ]

    for rev in reviews:
        print(f'Review: "{rev}"')
        res = predict_all(rev)
        print(f"  Overall : {res['overall']['label']} ({res['overall'].get('confidence', 0):.2%})")
        if res["aspects"]:
            for a in res["aspects"]:
                print(f"  Aspect  : {a['aspect']} → {a['label']} ({a['confidence']:.2%})")
        else:
            print("  Aspects : none detected")
        print("-" * 60)


if __name__ == "__main__":
    demo()