"""
Ethical Audit for EBC Political YouTube Comment Hate Speech Classifier.

Covers:
1. Privacy Audit: Scans raw unnormalized dataset for PII (phones, emails, URLs, @mentions)
   and verifies that the normalized dataset has zero unmasked PII.
2. Bias Audit: Evaluates the saved model (FPR, FNR, Macro-F1, Accuracy)
   across political/regional group mentions and script types.
"""

import json
import os
import re
import joblib
import pandas as pd
from scipy.sparse import hstack
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split

from preprocess import bpe_tokenize, load_subword_tokenizer, scan_dataset_pii

RAW_DATA_PATH = "data/ebc_comments_raw_unnormalized.csv"
NORM_DATA_PATH = "data/ebc_comments_preprocessed.csv"
MODEL_PATH = "models/best_hate_speech_model.joblib"
AUDIT_OUTPUT_PATH = "models/ethical_audit_results.json"

GROUP_PATTERNS = {
    "Tigray / TPLF": re.compile(
        r"ትግራይ|ትግሬ|ትግርኛ|ህወሓት|ህውሃት|ህወሀት|ወያነ|ወያኔ|ጁንታ|tigray|tigre|tplf|weyane|junta",
        re.IGNORECASE,
    ),
    "Oromo / Oromia": re.compile(r"ኦሮሞ|ኦሮሚያ|oromo|oromia", re.IGNORECASE),
    "Amhara": re.compile(r"አማራ|አማራ|amhara", re.IGNORECASE),
    "Eritrea": re.compile(r"ኤርትራ|ሻዕቢያ|ሻእቢያ|ሻብያ|eritrea|shaebia", re.IGNORECASE),
}


def compute_subgroup_metrics(y_true, y_pred) -> dict:
    """Compute accuracy, macro-F1, FPR, and FNR for a subgroup."""
    if len(y_true) == 0:
        return {"count": 0}
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0
    return {
        "count": int(len(y_true)),
        "actual_hate": int(sum(y_true)),
        "predicted_hate": int(sum(y_pred)),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "false_positive_rate": round(float(fpr), 4),
        "false_negative_rate": round(float(fnr), 4),
    }


def run_privacy_audit() -> dict:
    """Scan raw vs. normalized datasets for PII leakage."""
    raw_df = pd.read_csv(RAW_DATA_PATH, encoding="utf-8-sig")
    norm_df = pd.read_csv(NORM_DATA_PATH, encoding="utf-8-sig")
    return {
        "raw_pii_detected": scan_dataset_pii(raw_df, text_col="comment"),
        "normalized_pii_remaining": scan_dataset_pii(norm_df, text_col="normalized_comment"),
        "sanitized_dataset": NORM_DATA_PATH,
    }


def run_bias_audit() -> dict:
    """Audit the saved classifier on held-out test slices by group and script."""
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model not found at {MODEL_PATH}. Run src/train_and_evaluate.py first."
        )

    bundle = joblib.load(MODEL_PATH)
    word_char_vec = bundle["word_char_vec"]
    bpe_vec = bundle["bpe_vec"]
    bpe_tok = load_subword_tokenizer(bundle["bpe_path"])
    model = bundle["model"]
    threshold = bundle.get("threshold", 0.5)

    df = pd.read_csv(NORM_DATA_PATH, encoding="utf-8-sig")
    df["norm"] = df["normalized_comment"].fillna("").astype(str)
    df["y"] = df["label"].map({"Not Hate": 0, "Hate": 1})

    # Match the exact 70% Train / 15% Validation / 15% Test split
    _, temp_df = train_test_split(df, test_size=0.30, random_state=42, stratify=df["y"])
    _, test_df = train_test_split(temp_df, test_size=0.50, random_state=42, stratify=temp_df["y"])
    test_df = test_df.copy()

    test_bpe = [bpe_tokenize(t, bpe_tok) for t in test_df["norm"]]
    X_test = hstack([word_char_vec.transform(test_df["norm"]), bpe_vec.transform(test_bpe)]).tocsr()

    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X_test)[:, 1]
        test_df["y_pred"] = (probs >= threshold).astype(int)
    else:
        test_df["y_pred"] = model.predict(X_test)

    group_metrics = {}
    for group_name, pattern in GROUP_PATTERNS.items():
        mask = test_df["norm"].apply(lambda t: bool(pattern.search(t)))
        sub = test_df[mask]
        group_metrics[group_name] = compute_subgroup_metrics(sub["y"].tolist(), sub["y_pred"].tolist())

    ethiopic_re = re.compile(r"[\u1200-\u137F]")
    is_ethiopic = test_df["norm"].apply(lambda t: bool(ethiopic_re.search(t)))
    script_metrics = {
        "Ethiopic Script": compute_subgroup_metrics(
            test_df[is_ethiopic]["y"].tolist(), test_df[is_ethiopic]["y_pred"].tolist()
        ),
        "Latin / English / Other": compute_subgroup_metrics(
            test_df[~is_ethiopic]["y"].tolist(), test_df[~is_ethiopic]["y_pred"].tolist()
        ),
    }

    return {
        "audited_model": bundle["best_name"],
        "threshold": threshold,
        "test_set_size": int(len(test_df)),
        "political_regional_groups": group_metrics,
        "script_groups": script_metrics,
    }


def main():
    privacy_report = run_privacy_audit()
    bias_report = run_bias_audit()

    audit = {
        "privacy_audit": privacy_report,
        "bias_audit": bias_report,
    }
    os.makedirs(os.path.dirname(AUDIT_OUTPUT_PATH), exist_ok=True)
    with open(AUDIT_OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2)

    print("=== Privacy Audit ===")
    print(json.dumps(privacy_report, indent=2))
    print("\n=== Bias Audit (Test Set Subgroups) ===")
    print(json.dumps(bias_report, indent=2))


if __name__ == "__main__":
    main()
