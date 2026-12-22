# Amharic Hate Speech Detection in Self-Collected YouTube Comments: A Classification and NER Prototype

**Course:** Practical NLP System Project — Assignment 2 (Project 7)  
**Language:** Amharic  
**Data source:** Self-collected YouTube comments  
**Student / ID / Instructor / Course code:** Complete these fields before submission.  
**GitHub URL:** Add the final public repository URL before submission.

## Abstract

This project implements an Amharic-focused NLP prototype for binary hate-speech screening in public YouTube comments. The supplied project contains 1,762 self-collected comments from 17 EBC videos, with 110 Hate and 1652 Not Hate labels. A preprocessing pipeline applies Unicode normalization, Ethiopic character normalization, PII masking, tokenization and SentencePiece subword segmentation. Classification experiments compare seven saved model configurations. The selected Multinomial Naive Bayes model (SMOTE, threshold 0.65) achieved 0.6696 macro-F1 and 0.3902 Hate F1 on a 265-comment test set. A separate BIO-annotated NER corpus of 250 comments produced a best reported entity-level F1 of 0.8989 for an MEMM-style Logistic Regression tagger. Privacy and subgroup audits are included. Small test and subgroup supports limit the strength of fairness and generalization claims; outputs require human review.

## 1. Introduction and objectives

Project 7 in the Practical NLP System Project assignment requires a binary classifier (Hate vs. Not Hate) for YouTube comments in a local Ethiopian language and an audit for bias against political or regional groups. This project focuses on Amharic comments written primarily in Ethiopic script. The goal is to support research and human-assisted moderation, not to make autonomous decisions about users. Objectives are to (i) document a self-collected dataset, (ii) preprocess Amharic text while preserving meaningful negation and punctuation, (iii) train and compare classifiers, (iv) add NER as a complementary information-extraction task, (v) evaluate both tasks, and (vi) audit privacy and possible subgroup error differences.

## 2. Data source and collection

The repository identifies the source as self-collected YouTube comments extracted using YouTube Data API v3 and the Gather_comments.py script from 17 videos associated with the Ethiopian Broadcasting Corporation (EBC). The archived raw CSV contains 1,762 rows; the annotated and preprocessed CSVs each contain 1,762 rows. Labels are 1,652 Not Hate (93.8%) and 110 Hate (6.2%). The annotation rule treats identity-directed slurs, dehumanization, threats and incitement as Hate; political criticism, policy disagreement, praise and neutral questions are Not Hate. The dataset files include comment identifiers, video IDs/URLs, publication dates and collection dates. Collection is recorded in the project metadata as 16–19 December 2026. Public visibility does not itself establish consent for unrestricted redistribution; the project should follow YouTube API terms, minimize personal data, and avoid publishing unnecessary identifiers. The NER dataset contains 250 manually BIO-tagged comments.

## 3. Methodology

Preprocessing in src/preprocess.py removes HTML/control formatting, masks phone numbers, email addresses, URLs and @mentions, applies Unicode NFKC normalization and Ethiopic homophone-family mapping, and tokenizes words and punctuation. Stopword removal is optional; the primary text representation retains negation-bearing words. SentencePiece Unigram tokenization is trained on the training partition and combined with word and character TF-IDF features. The classification split recorded by the training pipeline is stratified 70%/15%/15%: 1,233 training, 264 validation and 265 test comments. SMOTE is applied to the training feature matrix only; validation and test remain untouched. Thresholds are selected on validation data. The classification task is binary. NER is a separate BIO sequence-labeling task with PERSON, ORG, LOC, GPE and custom GROUP labels; a rule-based baseline is compared with trainable token classifiers (MEMM-style Logistic Regression and LightGBM).

## 4. Classification evaluation

The saved evaluation_results.json reports the following results on the 265-comment test partition. Logistic Regression baseline: accuracy 0.9358, macro-F1 0.4834, Hate F1 0.0000. Logistic Regression with SMOTE/SentencePiece and threshold 0.30: accuracy 0.9472, macro-F1 0.6363, Hate precision 1.0000, recall 0.1765, F1 0.3000. MultinomialNB with SMOTE and threshold 0.65: accuracy 0.9057, macro-F1 0.6696, Hate precision 0.3333, recall 0.4706, F1 0.3902. ComplementNB has the same saved metrics. Calibrated LinearSVC: macro-F1 0.4834 and Hate F1 0.0000. Random Forest: macro-F1 0.5399 and Hate F1 0.1111. LightGBM: macro-F1 0.5843 and Hate F1 0.2000. MultinomialNB is the selected artifact because it has the highest saved validation macro-F1 (0.6597) and the highest test macro-F1 (0.6696) among listed models. Its confusion matrix is TN=232, FP=16, FN=9, TP=8. Thus it misses 9 of 17 Hate test examples and flags 16 Not Hate examples. Accuracy alone would obscure these errors.

## 5. NER evaluation

The separate NER corpus contains 250 comment sequences. The saved NER report compares a rule-based baseline (entity F1 0.6389), MEMM-style Logistic Regression (precision 0.9302, recall 0.8696, F1 0.8989), and LightGBM sequence tagger (F1 0.7447). The reported MEMM test support is 46 entity instances. The high score is promising but must be interpreted cautiously because the corpus and entity support are small and the dataset annotation procedure should be independently reviewed. NER is complementary: identifying a person, organization or group does not establish that the surrounding comment is hateful.

## 6. Ethical audit and limitations

The saved privacy audit detected one URL-bearing raw comment and zero phone numbers, emails or @mentions; the processed dataset reports zero remaining instances for all four scanned patterns. These are pattern-based checks, not proof that all identifying information has been removed. The saved bias audit evaluates group-mention subsets on the 265-comment test split. Supports are small: Tigray/TPLF n=20, Oromo/Oromia n=4, Amhara n=10 and Eritrea n=13; groups may overlap. Reported false-negative rates are high for several subsets (Tigray/TPLF 0.875, Amhara 1.000, Eritrea 1.000), but small denominators make these estimates unstable. They are warning signals for further data collection, not evidence of definitive group-level discrimination. Mitigations include more balanced and diverse annotation, independent annotator agreement, subgroup-specific error review, threshold calibration, privacy minimization, and mandatory human review. Key limitations are class imbalance, only 17 Hate examples in the test set, single-source EBC sampling, possible same-video leakage in a comment-level split, small NER corpus, and the binary label's inability to represent context or severity.

## 7. Conclusion and future work

The project delivers a working research pipeline for Amharic YouTube hate-speech screening, a complementary NER model, evaluation artifacts, privacy/fairness audit outputs and a Streamlit demo. The best saved classifier achieves macro-F1 0.6696 and Hate F1 0.3902, indicating that detection remains incomplete and false positives remain material. Future work should expand collection beyond EBC and across time, add a video-held-out evaluation, increase and independently validate Hate annotations, expand NER BIO annotations, report inter-annotator agreement, test multilingual/code-switched robustness, and evaluate human-in-the-loop moderation. The model must not be used as the sole basis for removing content or penalizing users.

## References

1. Assignment 2: Practical NLP System Project, course handout, Sections 1–6.
2. Google, “YouTube Data API v3 — CommentThreads: list,” official API documentation.
3. T. Kudo and J. Richardson, “SentencePiece: A simple and language independent subword tokenizer and detokenizer for Neural Text Processing,” EMNLP System Demonstrations, 2018.
4. T. S. N. et al. [Add the exact bibliographic source for any external Amharic NLP resources actually used; do not cite unverified sources.]
