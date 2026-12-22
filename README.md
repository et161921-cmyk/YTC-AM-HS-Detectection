# Amharic Hate Speech Detection in Self-Collected YouTube Comments: A Classification and NER Prototype

## Overview
Project 7: Amharic binary hate-speech detection in self-collected YouTube comments, with a complementary BIO-based NER component. This is a research prototype for human-assisted review, not an autonomous moderation authority.

## Dataset and provenance
- Source type: self-collected.
- Source: comments from 17 EBC YouTube videos, extracted using `Gather_comments.py` and YouTube Data API v3.
- Archived raw CSV: 1,762 rows.
- Annotated/preprocessed CSV: 1,762 rows; 110 Hate and 1652 Not Hate.
- NER BIO corpus: 250 comment sequences.
- Collection date recorded in metadata: 16–19 December 2026.
- Read `reports/Final_Project_Report.pdf` for method, evaluation and ethical audit.

Public visibility is not equivalent to unrestricted consent. Follow YouTube API terms, minimize identifiers, and do not republish unnecessary personal data. API keys must be stored in environment variables and must never be committed.

## Repository structure
- `data/`: raw, preprocessed, annotated and NER BIO datasets.
- `src/`: preprocessing, EDA, classification training, NER and ethical audit.
- `models/`: saved models and JSON evaluation/audit results.
- `app.py`: Streamlit live demo.
- `notebooks/09_evaluation_ethics_deployment.ipynb`: continuation from Stage 8.
- `tests/smoke_test.py`: saved-artifact inference checks.
- `reports/`: final DOCX/PDF report and presentation slides.

## Environment setup
Use Python 3.11–3.13 and install: `python -m pip install -r requirements.txt`. The serialized scikit-learn models were created with scikit-learn 1.9.1; use the pinned version to avoid pickle compatibility warnings.

## Run the project (from this directory)
```bash
python tests/smoke_test.py
python src/eda_and_quality_check.py
python src/train_and_evaluate.py
python src/ner_pipeline.py
python src/ethical_audit.py
streamlit run app.py
```

Training commands overwrite model artifacts and may take time. The existing `models/` directory contains saved outputs; run training only when you want to reproduce or update them.

## Evaluation snapshot
- Selected classifier: MultinomialNB (SMOTE, threshold 0.65).
- Test accuracy: 0.9057; macro-F1: 0.6696.
- Hate precision: 0.3333; recall: 0.4706; F1: 0.3902.
- NER MEMM Logistic Regression: entity precision 0.9302, recall 0.8696, F1 0.8989.

These results are based on the saved evaluation files. The classification test set has 17 Hate examples; the NER report has 46 test entities. Treat the metrics as preliminary.

## API key configuration
For comment collection, set `YOUTUBE_API_KEY` as an environment variable. Do not hard-code keys in `Gather_comments.py` or commit `.env` files.

## Ethical and usage limitations
The dataset is source-limited and class-imbalanced. Group audit samples are small, so subgroup metrics are descriptive rather than conclusive. Model errors may wrongly flag legitimate political speech or miss harmful comments. Require trained human review, provide appeal/override processes, and do not use predictions as sole evidence for enforcement.
## Live Demo

Try the Amharic Hate Speech Detection application:

https://et161921-cmyk-ytc-am-hs-detectection-app-pbelj6.streamlit.app

## GitHub Repository

https://github.com/et161921-cmyk/YTC-AM-HS-Detectection

## How to Test the Live Demo

1. Open the Streamlit application.
2. Select the Check a Comment tab.
3. Enter an Amharic YouTube comment.
4. Click the prediction button.
5. Review the predicted class:
   - 0 = Not Hate
   - 1 = Hate
6. Remember that predictions are experimental
   and require human verification.
