# Data Directory

This directory stores datasets for the sentiment and ABSA models.

## Folders

- `raw/`: Raw datasets downloaded from HuggingFace and Kaggle.
- `processed/`: Processed datasets and intermediate files like confusion matrices.

## Datasets

1. **Amazon Reviews 2023 (`amazon_sentiment.csv`)**
   - Source: HuggingFace (`McAuley-Lab/Amazon-Reviews-2023`)
   - Purpose: Stage 1 Overall Sentiment Analysis.
   - Label Mapping:
     - 1, 2 stars -> Negative (0)
     - 3 stars -> Neutral (1)
     - 4, 5 stars -> Positive (2)

2. **SemEval 2014 Task 4 (`semeval_absa_clean.csv`)**
   - Source: Kaggle (`charitarth/semeval-2014-task-4`)
   - Purpose: Stage 2 Aspect-Based Sentiment Analysis.
   - Label Mapping:
     - Negative -> 0
     - Neutral -> 1
     - Positive -> 2
     - Conflicts are removed.

> **Note**: If Kaggle downloads fail inside `src/data_loader.py`, download SemEval 2014 Task 4 manually from Kaggle and place `semeval2014_absa.csv` in `data/raw/`.
