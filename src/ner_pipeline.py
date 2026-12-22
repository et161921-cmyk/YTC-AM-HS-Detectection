"""
Step 5 — Amharic Named Entity Recognition (NER) Pipeline.

Entity Categories:
- PERSON: Person's name (e.g., አብይ አህመድ)
- ORG: Organization / party / media (e.g., ኢቢሲ, ብልጽግና, ህወሓት)
- LOC: Location / city / landmark (e.g., አዲስ አበባ, መቀሌ, አሰብ)
- GPE: Geopolitical entity (e.g., ኢትዮጵያ, ኤርትራ, ትግራይ)
- DATE: Date / year (e.g., 2018, ሰኔ 15)
- GROUP: Custom entity — named social/ethnic group (e.g., አማራ, ኦሮሞ, ትግሬ)

Compares:
1. Rule-Based NER Baseline (core gazetteer + regex)
2. Trainable Sequence-Labeling NER (MEMM LogisticRegression with context window [-2..+2] & Amharic affixes)
3. Trainable Sequence-Labeling NER (LightGBM Sequence Tagger)

Evaluates entity-level Precision, Recall, and F1 using seqeval.
"""

import json
import os
import re
import joblib
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

NER_DATA_PATH = "data/ebc_ner_bio.csv"
MODEL_DIR = "models"
BEST_NER_PATH = os.path.join(MODEL_DIR, "best_ner_model.joblib")
NER_RESULTS_PATH = os.path.join(MODEL_DIR, "ner_evaluation_results.json")

# Minimal Rule-Based Baseline lexicon (covers only core high-frequency terms)
RULE_BASELINE = [
    (["አብይ", "አህመድ"], "PERSON"),
    (["አብይ"], "PERSON"),
    (["ብርሃኑ", "ነጋ"], "PERSON"),
    (["ጌታቸው", "ረዳ"], "PERSON"),
    (["ኢቢሲ"], "ORG"),
    (["ወያኔ"], "ORG"),
    (["ህወሓት"], "ORG"),
    (["ፋኖ"], "ORG"),
    (["አዲስ", "አበባ"], "LOC"),
    (["ኢትዮጵያ"], "GPE"),
    (["ኤርትራ"], "GPE"),
    (["ትግራይ"], "GPE"),
    (["አማራ"], "GROUP"),
    (["ኦሮሞ"], "GROUP"),
]


def rule_based_predict(tokens: list) -> list:
    """Rule-based baseline NER tagger using core dictionary + year regex."""
    tags = ["O"] * len(tokens)
    i = 0
    while i < len(tokens):
        matched = False
        for span, label in RULE_BASELINE:
            n = len(span)
            if i + n <= len(tokens) and tokens[i:i + n] == span:
                tags[i] = f"B-{label}"
                for j in range(1, n):
                    tags[i + j] = f"I-{label}"
                i += n
                matched = True
                break
        if not matched:
            if re.fullmatch(r"(?:19|20)\d{2}", tokens[i]):
                tags[i] = "B-DATE"
            i += 1
    return tags


def word_features(tokens: list, i: int) -> dict:
    """Extract rich Amharic morphological and [-2..+2] context features for token i."""
    w = tokens[i]
    feats = {
        "bias": 1.0,
        "word": w,
        "word.lower": w.lower(),
        "word.len": len(w),
        "word.isdigit": w.isdigit(),
        "word.has_ethiopic": any("\u1200" <= c <= "\u137F" for c in w),
        "prefix1": w[:1],
        "prefix2": w[:2],
        "prefix3": w[:3],
        "suffix1": w[-1:],
        "suffix2": w[-2:],
        "suffix3": w[-3:],
    }
    for offset, name in [(-2, "m2"), (-1, "m1"), (1, "p1"), (2, "p2")]:
        idx = i + offset
        if 0 <= idx < len(tokens):
            nw = tokens[idx]
            feats[f"{name}.word"] = nw
            feats[f"{name}.prefix2"] = nw[:2]
            feats[f"{name}.suffix2"] = nw[-2:]
        else:
            feats[f"{name}.BOUNDARY"] = True
    return feats


def sentences_to_xy(df_slice):
    X_feats, y_tags = [], []
    for _, r in df_slice.iterrows():
        toks = json.loads(r["tokens"])
        tags = json.loads(r["bio_tags"])
        for i in range(len(toks)):
            X_feats.append(word_features(toks, i))
            y_tags.append(tags[i])
    return X_feats, y_tags


def decode_sentences(model, vec: DictVectorizer, df_slice) -> list:
    """Predict BIO tag sequences per sentence."""
    all_preds = []
    for _, r in df_slice.iterrows():
        toks = json.loads(r["tokens"])
        feats = [word_features(toks, i) for i in range(len(toks))]
        X = vec.transform(feats)
        preds = list(model.predict(X))
        # Enforce valid BIO transition (I-X cannot start without B-X/I-X)
        for j, tag in enumerate(preds):
            if tag.startswith("I-"):
                ent = tag[2:]
                if j == 0 or not (preds[j - 1] == f"B-{ent}" or preds[j - 1] == f"I-{ent}"):
                    preds[j] = f"B-{ent}"
        all_preds.append(preds)
    return all_preds


def evaluate_ner(y_true_seqs: list, y_pred_seqs: list, name: str) -> dict:
    # Import seqeval only for training/evaluation; inference does not need it.
    from seqeval.metrics import classification_report as seq_report
    from seqeval.metrics import f1_score as seq_f1
    from seqeval.metrics import precision_score as seq_precision
    from seqeval.metrics import recall_score as seq_recall
    return {
        "model": name,
        "precision": round(float(seq_precision(y_true_seqs, y_pred_seqs, zero_division=0)), 4),
        "recall": round(float(seq_recall(y_true_seqs, y_pred_seqs, zero_division=0)), 4),
        "f1": round(float(seq_f1(y_true_seqs, y_pred_seqs, zero_division=0)), 4),
        "report": seq_report(y_true_seqs, y_pred_seqs, zero_division=0),
    }


def extract_entities(tokens: list, tags: list) -> list:
    """Convert BIO tags back into (entity_text, entity_type) pairs."""
    entities = []
    cur_words, cur_type = [], None
    for tok, tag in zip(tokens, tags):
        if tag.startswith("B-"):
            if cur_words:
                entities.append((" ".join(cur_words), cur_type))
            cur_words = [tok]
            cur_type = tag[2:]
        elif tag.startswith("I-") and cur_type == tag[2:]:
            cur_words.append(tok)
        else:
            if cur_words:
                entities.append((" ".join(cur_words), cur_type))
                cur_words, cur_type = [], None
    if cur_words:
        entities.append((" ".join(cur_words), cur_type))
    return entities


def main():
    df = pd.read_csv(NER_DATA_PATH, encoding="utf-8-sig")
    train_df, temp_df = train_test_split(df, test_size=0.30, random_state=42)
    val_df, test_df = train_test_split(temp_df, test_size=0.50, random_state=42)

    print(f"NER Split -> Train: {len(train_df)} | Validation: {len(val_df)} | Test: {len(test_df)}")

    y_val_seqs = [json.loads(s) for s in val_df["bio_tags"]]
    y_test_seqs = [json.loads(s) for s in test_df["bio_tags"]]

    # 1. Rule-Based Baseline
    pred_rule_test = [rule_based_predict(json.loads(s)) for s in test_df["tokens"]]
    res_rule = evaluate_ner(y_test_seqs, pred_rule_test, "Rule-Based NER (Baseline)")

    # Vectorize token features on 70% training split
    X_train_dicts, y_train = sentences_to_xy(train_df)
    vec = DictVectorizer(sparse=True)
    X_train = vec.fit_transform(X_train_dicts)

    # 2. Trainable Sequence-Labeling MEMM (LogisticRegression)
    memm = LogisticRegression(C=2.0, max_iter=1000, random_state=42)
    memm.fit(X_train, y_train)
    val_memm = evaluate_ner(y_val_seqs, decode_sentences(memm, vec, val_df), "MEMM Sequence Tagger (Val)")
    res_memm = evaluate_ner(y_test_seqs, decode_sentences(memm, vec, test_df), "MEMM Sequence Tagger (LogisticRegression)")
    res_memm["val_f1"] = val_memm["f1"]

    # 3. Trainable Sequence-Labeling LightGBM
    lgbm_ner = LGBMClassifier(n_estimators=200, learning_rate=0.08, random_state=42, n_jobs=-1, verbose=-1)
    lgbm_ner.fit(X_train, y_train)
    val_lgbm = evaluate_ner(y_val_seqs, decode_sentences(lgbm_ner, vec, val_df), "LightGBM Sequence Tagger (Val)")
    res_lgbm = evaluate_ner(y_test_seqs, decode_sentences(lgbm_ner, vec, test_df), "LightGBM Sequence Tagger")
    res_lgbm["val_f1"] = val_lgbm["f1"]

    res_rule["val_f1"] = evaluate_ner(
        y_val_seqs, [rule_based_predict(json.loads(s)) for s in val_df["tokens"]], "Rule Val"
    )["f1"]

    results = [res_rule, res_memm, res_lgbm]
    candidates = [
        (res_memm["val_f1"], memm, res_memm),
        (res_lgbm["val_f1"], lgbm_ner, res_lgbm),
    ]
    best_val, best_model, best_res = max(candidates, key=lambda x: x[0])

    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(
        {"vectorizer": vec, "model": best_model, "best_name": best_res["model"]},
        BEST_NER_PATH,
    )
    with open(NER_RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    for r in results:
        print(f"\n=== {r['model']} ===")
        print(f"Val F1: {r['val_f1']} | Test Precision: {r['precision']} | Test Recall: {r['recall']} | Test F1: {r['f1']}")
        print(r["report"])

    print(f"Saved best NER model ({best_res['model']}, Test F1={best_res['f1']}) to {BEST_NER_PATH}")


if __name__ == "__main__":
    main()
