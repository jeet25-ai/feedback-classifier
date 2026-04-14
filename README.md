# FeedbackLens: Transformer-Based Customer Feedback Classification

FeedbackLens is a two-stage NLP pipeline leveraging DistilBERT for complete customer review analysis.

## Pipeline Architecture

```text
Input Review -> [ Stage 1: Overall Sentiment ] -> Positive / Neutral / Negative
                       |
                       v
                [ Aspect Extractor ] -> Identifies Delivery, Price, Quality, etc.
                       |
                       v
                [ Stage 2: ABSA ] -> Aspect-Specific Sentiment 
```

## Setup

1. Install requirements:
```bash
pip install -r requirements.txt
```

2. Generate or download data:
```bash
python src/data_loader.py
```

## Training

Train the models in this order:
```bash
python src/train_baseline.py
python src/train_sentiment.py
python src/train_absa.py
```

## Evaluation

Run comprehensive metrics generation:
```bash
python src/evaluate.py
```

## Web Application

Launch the Streamlit frontend:
```bash
cd app
streamlit run streamlit_app.py
```

## Credits

- HuggingFace Transformers
- Amazon Reviews 2023
- SemEval 2014 Task 4 Dataset
