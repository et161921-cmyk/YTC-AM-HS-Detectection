"""
Train and evaluate binary Hate Speech classifiers (Hate vs. Not Hate)
on normalized & tokenized EBC political YouTube comments.

Split: 70% Train (SMOTE 1:1 balanced) / 15% Validation (threshold & model selection) / 15% Test.
"""

import json
import os
import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from lightgbm import LGBMClassifier
from scipy.sparse import hstack
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import ComplementNB, MultinomialNB
from sklearn.pipeline import FeatureUnion
from sklearn.svm import LinearSVC

from preprocess import bpe_tokenize, train_subword_tokenizer

DATA_PATH = "data/ebc_comments_preprocessed.csv"
MODEL_DIR = "models"
BPE_PATH = os.path.join(MODEL_DIR, "amharic_sp.model")
MODEL_PATH = os.path.join(MODEL_DIR, "best_hate_speech_model.joblib")
RESULTS_PATH = os.path.join(MODEL_DIR, "evaluation_results.json")


def build_feature_matrix(train_norm, val_norm, test_norm, train_bpe, val_bpe, test_bpe):
    """Build 3-view TF-IDF features: SentencePiece subwords, word n-grams, and char_wb n-grams."""
    word_char_vec = FeatureUnion([
        ("word_tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=10000, sublinear_tf=True)),
        ("char_tfidf", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=15000, sublinear_tf=True)),
    ])
    bpe_vec = TfidfVectorizer(ngram_range=(1, 2), max_features=10000, sublinear_tf=True)

    X_train = hstack([word_char_vec.fit_transform(train_norm), bpe_vec.fit_transform(train_bpe)]).tocsr()
    X_val = hstack([word_char_vec.transform(val_norm), bpe_vec.transform(val_bpe)]).tocsr()
    X_test = hstack([word_char_vec.transform(test_norm), bpe_vec.transform(test_bpe)]).tocsr()
    return X_train, X_val, X_test, word_char_vec, bpe_vec


def evaluate_predictions(y_true, y_pred, name: str, val_macro_f1: float = 0.0) -> dict:
    """Compute binary and macro evaluation metrics."""
    cm = confusion_matrix(y_true, y_pred).tolist()
    return {
        "model": name,
        "val_macro_f1": round(float(val_macro_f1), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision_hate": round(float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
        "recall_hate": round(float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
        "f1_hate": round(float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "confusion_matrix": cm,
        "report": classification_report(
            y_true, y_pred, target_names=["Not Hate", "Hate"], zero_division=0
        ),
    }


def tune_threshold_on_val(model, X_val, y_val) -> tuple[float, float]:
    """Tune decision threshold on the 15% validation set to maximize Macro-F1."""
    val_probs = model.predict_proba(X_val)[:, 1]
    best_th, best_f1 = 0.50, -1.0
    for th in np.arange(0.30, 0.80, 0.05):
        preds = (val_probs >= th).astype(int)
        mf1 = f1_score(y_val, preds, average="macro", zero_division=0)
        if mf1 > best_f1:
            best_f1 = float(mf1)
            best_th = float(round(th, 2))
    return best_th, best_f1


def main():
    df = pd.read_csv(DATA_PATH, encoding="utf-8-sig")
    df["norm"] = df["normalized_comment"].fillna("").astype(str)
    df["y"] = df["label"].map({"Not Hate": 0, "Hate": 1})

    # 70% Train / 15% Validation / 15% Test (stratified)
    train_df, temp_df = train_test_split(df, test_size=0.30, random_state=42, stratify=df["y"])
    val_df, test_df = train_test_split(temp_df, test_size=0.50, random_state=42, stratify=temp_df["y"])

    print(
        f"Split sizes -> Train: {len(train_df)} (70%) | "
        f"Validation: {len(val_df)} (15%) | Test: {len(test_df)} (15%)"
    )

    # Train SentencePiece Unigram subword tokenizer on 70% training split only
    bpe_tok = train_subword_tokenizer(train_df["norm"].tolist(), save_path=BPE_PATH, vocab_size=2000)
    train_bpe = [bpe_tokenize(t, bpe_tok) for t in train_df["norm"]]
    val_bpe = [bpe_tokenize(t, bpe_tok) for t in val_df["norm"]]
    test_bpe = [bpe_tokenize(t, bpe_tok) for t in test_df["norm"]]

    X_train, X_val, X_test, word_char_vec, bpe_vec = build_feature_matrix(
        train_df["norm"].tolist(), val_df["norm"].tolist(), test_df["norm"].tolist(),
        train_bpe, val_bpe, test_bpe,
    )
    y_train = train_df["y"].to_numpy()
    y_val = val_df["y"].to_numpy()
    y_test = test_df["y"].to_numpy()

    # Balance 70% Training Set 1:1 (Hate == Not Hate) using SMOTE
    smote = SMOTE(random_state=42, k_neighbors=5)
    X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)
    print(
        f"SMOTE Balanced Train -> Not Hate: {int((y_train_smote == 0).sum())} | "
        f"Hate: {int((y_train_smote == 1).sum())}"
    )

    # 1. Baseline Logistic Regression (unbalanced)
    lr_base = LogisticRegression(max_iter=1000, random_state=42)
    lr_base.fit(X_train, y_train)
    val_f1_base = f1_score(y_val, lr_base.predict(X_val), average="macro", zero_division=0)
    res_base = evaluate_predictions(y_test, lr_base.predict(X_test), "LogisticRegression (Baseline)", val_f1_base)

    # 2. SMOTE-Balanced Logistic Regression + SentencePiece (threshold tuned on Val)
    lr_smote = LogisticRegression(C=10.0, max_iter=1000, class_weight="balanced", random_state=42)
    lr_smote.fit(X_train_smote, y_train_smote)
    th_lr, val_f1_lr = tune_threshold_on_val(lr_smote, X_val, y_val)
    preds_lr = (lr_smote.predict_proba(X_test)[:, 1] >= th_lr).astype(int)
    res_lr_smote = evaluate_predictions(
        y_test, preds_lr, f"LogisticRegression (SMOTE + SentencePiece, th={th_lr})", val_f1_lr
    )

    # 3. Calibrated LinearSVC (Balanced on SMOTE)
    cal_svc = CalibratedClassifierCV(LinearSVC(C=1.5, random_state=42), cv=5)
    cal_svc.fit(X_train_smote, y_train_smote)
    th_svc, val_f1_svc = tune_threshold_on_val(cal_svc, X_val, y_val)
    preds_svc = (cal_svc.predict_proba(X_test)[:, 1] >= th_svc).astype(int)
    res_svc = evaluate_predictions(
        y_test, preds_svc, f"Calibrated LinearSVC (SMOTE, th={th_svc})", val_f1_svc
    )

    # 4. LightGBM (SMOTE Balanced)
    lgbm = LGBMClassifier(
        n_estimators=300,
        learning_rate=0.05,
        num_leaves=31,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )
    lgbm.fit(X_train_smote, y_train_smote)
    th_lgbm, val_f1_lgbm = tune_threshold_on_val(lgbm, X_val, y_val)
    preds_lgbm = (lgbm.predict_proba(X_test)[:, 1] >= th_lgbm).astype(int)
    res_lgbm = evaluate_predictions(
        y_test, preds_lgbm, f"LightGBM (SMOTE, th={th_lgbm})", val_f1_lgbm
    )

    # 5. Multinomial Naive Bayes (Traditional NLP Baseline on SMOTE)
    mnb = MultinomialNB(alpha=0.5)
    mnb.fit(X_train_smote, y_train_smote)
    th_mnb, val_f1_mnb = tune_threshold_on_val(mnb, X_val, y_val)
    preds_mnb = (mnb.predict_proba(X_test)[:, 1] >= th_mnb).astype(int)
    res_mnb = evaluate_predictions(
        y_test, preds_mnb, f"MultinomialNB (SMOTE, th={th_mnb})", val_f1_mnb
    )

    # 6. Complement Naive Bayes (Imbalance-aware NB on SMOTE)
    cnb = ComplementNB(alpha=0.5)
    cnb.fit(X_train_smote, y_train_smote)
    th_cnb, val_f1_cnb = tune_threshold_on_val(cnb, X_val, y_val)
    preds_cnb = (cnb.predict_proba(X_test)[:, 1] >= th_cnb).astype(int)
    res_cnb = evaluate_predictions(
        y_test, preds_cnb, f"ComplementNB (SMOTE, th={th_cnb})", val_f1_cnb
    )

    # 7. Random Forest (Tree-based Comparison on SMOTE)
    rf = RandomForestClassifier(
        n_estimators=300, max_depth=30, class_weight="balanced", random_state=42, n_jobs=-1
    )
    rf.fit(X_train_smote, y_train_smote)
    th_rf, val_f1_rf = tune_threshold_on_val(rf, X_val, y_val)
    preds_rf = (rf.predict_proba(X_test)[:, 1] >= th_rf).astype(int)
    res_rf = evaluate_predictions(
        y_test, preds_rf, f"RandomForest (SMOTE, th={th_rf})", val_f1_rf
    )

    results = [res_base, res_lr_smote, res_mnb, res_cnb, res_svc, res_rf, res_lgbm]
    candidates = [
        (val_f1_base, lr_base, res_base, 0.50),
        (val_f1_lr, lr_smote, res_lr_smote, th_lr),
        (val_f1_mnb, mnb, res_mnb, th_mnb),
        (val_f1_cnb, cnb, res_cnb, th_cnb),
        (val_f1_svc, cal_svc, res_svc, th_svc),
        (val_f1_rf, rf, res_rf, th_rf),
        (val_f1_lgbm, lgbm, res_lgbm, th_lgbm),
    ]
    best_val_score, best_model, best_res, best_model_th = max(candidates, key=lambda x: x[0])

    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(
        {
            "word_char_vec": word_char_vec,
            "bpe_vec": bpe_vec,
            "bpe_path": BPE_PATH,
            "model": best_model,
            "best_name": best_res["model"],
            "threshold": best_model_th,
        },
        MODEL_PATH,
    )
    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    for r in results:
        print(f"\n=== {r['model']} ===")
        print(
            f"Val Macro-F1: {r['val_macro_f1']} | Test Acc: {r['accuracy']} | "
            f"Test Macro-F1: {r['macro_f1']} | Hate P: {r['precision_hate']} | "
            f"Hate R: {r['recall_hate']} | Hate F1: {r['f1_hate']}"
        )
        print(r["report"])

    print(
        f"Saved best model ({best_res['model']}, Val Macro-F1={best_val_score:.4f}, "
        f"Test Macro-F1={best_res['macro_f1']}) to {MODEL_PATH}"
    )


if __name__ == "__main__":
    main()
