
import importlib
import json
import os
import subprocess
import sys
import joblib
import pandas as pd
import streamlit as st
from scipy.sparse import hstack
from streamlit.runtime.scriptrunner import get_script_run_ctx

if get_script_run_ctx() is None:
    subprocess.run([sys.executable, "-m", "streamlit", "run", os.path.abspath(__file__)], check=False)
    sys.exit(0)

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(PROJECT_DIR)
src_dir = os.path.join(PROJECT_DIR, "src")
if src_dir not in sys.path:
    sys.path.insert(0, src_dir)
import preprocess as _preprocess  # noqa: E402
importlib.reload(_preprocess)
from preprocess import anonymize_text, bpe_tokenize, clean_text, load_subword_tokenizer, tokenize_text  # noqa: E402
from ner_pipeline import extract_entities, word_features  # noqa: E402

MODEL_PATH = "models/best_hate_speech_model.joblib"
NER_MODEL_PATH = "models/best_ner_model.joblib"
EVAL_PATH = "models/evaluation_results.json"
NER_EVAL_PATH = "models/ner_evaluation_results.json"
AUDIT_PATH = "models/ethical_audit_results.json"
LOGO_PATH = "assets/aastu_logo.jpg"

st.set_page_config(
    page_title="Amharic YouTube Hate Speech Detector",
    page_icon=LOGO_PATH if os.path.exists(LOGO_PATH) else "🛡️",
    layout="wide",
)

# Clean, minimal styling for readability
st.markdown(
    """
    <style>
    .block-container { padding-top: 1.8rem; padding-bottom: 2rem; max-width: 1080px; }
    .result-box { padding: 1.1rem 1.3rem; border-radius: 10px; margin: 0.75rem 0; }
    .result-safe { background-color: #eef9f1; border-left: 5px solid #2e7d32; color: #1b5e20; }
    .result-hate { background-color: #fdeeee; border-left: 5px solid #c62828; color: #8e0000; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_model_bundle(_mtime: float):
    if os.path.exists(MODEL_PATH):
        return joblib.load(MODEL_PATH)
    return None


model_mtime = os.path.getmtime(MODEL_PATH) if os.path.exists(MODEL_PATH) else 0.0
bundle = load_model_bundle(model_mtime)


@st.cache_resource
def load_ner_bundle(_mtime: float):
    if os.path.exists(NER_MODEL_PATH):
        return joblib.load(NER_MODEL_PATH)
    return None


ner_mtime = os.path.getmtime(NER_MODEL_PATH) if os.path.exists(NER_MODEL_PATH) else 0.0
ner_bundle = load_ner_bundle(ner_mtime)

# Header
col_logo, col_title = st.columns([1, 9], vertical_alignment="center")
with col_logo:
    if os.path.exists(LOGO_PATH):
        st.image(LOGO_PATH, width=80)
with col_title:
    st.markdown("## Amharic YouTube 'Comments' Hate Speech Detector")
    st.write(
        "Check EBC political YouTube comments for hate speech while automatically protecting personal privacy."
    )

# Quick status bar
m1, m2, m3 = st.columns(3)
m1.metric("EBC Dataset", "1,762 Amharic Comments", "Short & clear (17 EBC videos)")
m2.metric("Active Model", bundle["best_name"].split(" (")[0] if bundle else "Not trained", "70 / 15 / 15 split")
m3.metric("Privacy Protection", "Active", "Masks phones, emails, URLs & @users")

st.divider()

tab_demo, tab_eval, tab_audit = st.tabs([
    "Check a Comment",
    "Model Performance",
    "Privacy & Fairness Audit",
])

with tab_demo:
    if bundle is None:
        st.warning("No trained model found yet. Please run `python src/train_and_evaluate.py` first.")

    samples = {
        "Write my own": "",
        "Normal Praise (Amharic)": "በሙሉ ልብ አምንሀለሁ ጀግንነትህ ሊካድ የማይችል ነው።",
        "Political Question (English)": "Why did he sign the agreement if he did not accept the boundary?",
        "Hate Speech (Amharic)": "አፈር ብላ ውሸታም ባንዳ ትግሬ ሁሉ ከሀዲ ነው",
        "Privacy Test (Phone & Link)": "ለበለጠ መረጃ በ +251911223344 ወይም test@example.com ይደውሉ @user123 https://ebc.et",
    }

    choice = st.radio(
        "Try a quick example or write your own:",
        list(samples.keys()),
        horizontal=True,
    )

    user_input = st.text_area(
        "YouTube Comment:",
        value=samples[choice],
        height=105,
        placeholder="Paste or type an Amharic or English YouTube comment here...",
    )

    if st.button("Check Comment", type="primary", use_container_width=False):
        if not user_input.strip():
            st.info("Please enter a comment above first.")
        else:
            anon_text, pii_counts = anonymize_text(user_input)
            cleaned = clean_text(user_input)
            total_pii = sum(pii_counts.values())

            if total_pii > 0:
                st.info(
                    f"Privacy check: Masked {total_pii} personal item(s) "
                    f"(phones: {pii_counts['phone']}, emails: {pii_counts['email']}, "
                    f"links: {pii_counts['url']}, mentions: {pii_counts['mention']}) before analysis."
                )

            if bundle is not None:
                bpe_path = bundle.get("bpe_path", "models/amharic_sp.model")
                bpe_tok = load_subword_tokenizer(bpe_path)
                bpe_str = bpe_tokenize(cleaned, bpe_tok) if bpe_tok is not None else cleaned

                if "word_char_vec" in bundle and "bpe_vec" in bundle:
                    vec = hstack([
                        bundle["word_char_vec"].transform([cleaned]),
                        bundle["bpe_vec"].transform([bpe_str]),
                    ]).tocsr()
                else:
                    vec = bundle["vectorizer"].transform([cleaned])

                threshold = bundle.get("threshold", 0.5)
                if hasattr(bundle["model"], "predict_proba"):
                    prob = float(bundle["model"].predict_proba(vec)[0][1])
                    pred = int(prob >= threshold)
                else:
                    prob = None
                    pred = int(bundle["model"].predict(vec)[0])

                if pred == 1:
                    conf = f"Hate speech score: **{prob:.0%}** (threshold {threshold:.0%})" if prob is not None else ""
                    st.markdown(
                        f'<div class="result-box result-hate"><strong>Result: Hate Speech Detected</strong><br>{conf}</div>',
                        unsafe_allow_html=True,
                    )
                else:
                    conf = f"Hate speech score: **{prob:.0%}** (below {threshold:.0%} threshold)" if prob is not None else ""
                    st.markdown(
                        f'<div class="result-box result-safe"><strong>Result: Not Hate (Safe / Normal Discourse)</strong><br>{conf}</div>',
                        unsafe_allow_html=True,
                    )

                if ner_bundle is not None:
                    ner_toks = tokenize_text(cleaned)
                    if ner_toks:
                        ner_feats = [word_features(ner_toks, i) for i in range(len(ner_toks))]
                        ner_X = ner_bundle["vectorizer"].transform(ner_feats)
                        ner_tags = list(ner_bundle["model"].predict(ner_X))
                        entities = extract_entities(ner_toks, ner_tags)
                        if entities:
                            ent_badges = " | ".join(f"`{txt}` (**{etype}**)" for txt, etype in entities)
                            st.markdown(f"**Named Entities Extracted (NER):** {ent_badges}")
                            st.caption("Note: NER identifies who or what is mentioned; mentioning a GROUP or PERSON does not automatically mean hate speech.")

                with st.expander("See how the comment was cleaned & tokenized"):
                    st.markdown("**1. After Privacy Masking:**")
                    st.code(anon_text, language=None)
                    st.markdown("**2. After Amharic Normalization & Stopword Removal:**")
                    st.code(cleaned, language=None)
                    st.markdown("**3. SentencePiece Subword Tokens:**")
                    st.code(bpe_str, language=None)

with tab_eval:
    st.subheader("How Well Do the Models Perform?")
    st.write(
        "Evaluated on the held-out **15% Test Set (265 Amharic comments)** after training on the "
        "**70% SMOTE-balanced Training Set** and tuning on the **15% Validation Set**."
    )
    if os.path.exists(EVAL_PATH):
        with open(EVAL_PATH, "r", encoding="utf-8") as f:
            eval_data = json.load(f)

        summary_df = pd.DataFrame([
            {
                "Model": r["model"],
                "Val Macro-F1": r.get("val_macro_f1", "-"),
                "Test Accuracy": r["accuracy"],
                "Test Macro-F1": r["macro_f1"],
                "Hate Precision": r["precision_hate"],
                "Hate Recall": r["recall_hate"],
                "Hate F1": r["f1_hate"],
            }
            for r in eval_data
        ])
        st.dataframe(summary_df, use_container_width=True, hide_index=True)

        chart_df = summary_df.set_index("Model")[["Test Accuracy", "Test Macro-F1", "Hate F1"]]
        st.bar_chart(chart_df)

        with st.expander("Detailed Classification Reports"):
            for r in eval_data:
                st.markdown(f"**{r['model']}**")
                st.text(r["report"])
    else:
        st.info("Run `python src/train_and_evaluate.py` to generate evaluation results.")

    if os.path.exists(NER_EVAL_PATH):
        st.divider()
        st.subheader("Named Entity Recognition (NER) Evaluation")
        with open(NER_EVAL_PATH, "r", encoding="utf-8") as f:
            ner_eval_data = json.load(f)
        ner_df = pd.DataFrame([
            {
                "NER Model": r["model"],
                "Val F1": r.get("val_f1", "-"),
                "Test Precision": r["precision"],
                "Test Recall": r["recall"],
                "Test Entity F1": r["f1"],
            }
            for r in ner_eval_data
        ])
        st.dataframe(ner_df, use_container_width=True, hide_index=True)

with tab_audit:
    st.subheader("Ethical Audit: Privacy & Fairness")
    if os.path.exists(AUDIT_PATH):
        with open(AUDIT_PATH, "r", encoding="utf-8") as f:
            audit_data = json.load(f)

        priv = audit_data.get("privacy_audit", {})
        raw_pii = priv.get("raw_pii_detected", {})
        clean_pii = priv.get("normalized_pii_remaining", {})

        st.markdown("#### 1. Privacy Protection Check")
        c1, c2 = st.columns(2)
        c1.info(
            f"**Raw Amharic Comments (1,762):** Found `{raw_pii.get('rows_with_pii', 0)}` comment(s) "
            f"with personal info (`{raw_pii.get('phone', 0)}` phones, `{raw_pii.get('url', 0)}` links, "
            f"`{raw_pii.get('mention', 0)}` @mentions)."
        )
        c2.success(
            f"**Cleaned Dataset (1,762):** `{clean_pii.get('rows_with_pii', 0)}` personal items remaining. "
            "All PII is masked before model training."
        )

        st.markdown("#### 2. Fairness Across Political & Regional Groups")
        grp_df = pd.DataFrame.from_dict(
            audit_data["bias_audit"]["political_regional_groups"], orient="index"
        ).reset_index().rename(columns={
            "index": "Group Mentioned",
            "count": "Comments",
            "actual_hate": "Actual Hate",
            "predicted_hate": "Flagged Hate",
            "accuracy": "Accuracy",
            "macro_f1": "Macro-F1",
            "false_positive_rate": "False Positive Rate",
            "false_negative_rate": "False Negative Rate",
        })
        st.dataframe(grp_df, use_container_width=True, hide_index=True)

        st.markdown("#### 3. Fairness Across Script Types")
        scr_df = pd.DataFrame.from_dict(
            audit_data["bias_audit"]["script_groups"], orient="index"
        ).reset_index().rename(columns={
            "index": "Script",
            "count": "Comments",
            "actual_hate": "Actual Hate",
            "predicted_hate": "Flagged Hate",
            "accuracy": "Accuracy",
            "macro_f1": "Macro-F1",
            "false_positive_rate": "False Positive Rate",
            "false_negative_rate": "False Negative Rate",
        })
        st.dataframe(scr_df, use_container_width=True, hide_index=True)
    else:
        st.info("Run `python src/ethical_audit.py` to generate the ethical audit report.")
