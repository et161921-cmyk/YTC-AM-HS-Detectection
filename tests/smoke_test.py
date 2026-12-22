"""Lightweight artifact and inference smoke tests. Run from project root: python tests/smoke_test.py"""
import os, sys, json, joblib
from pathlib import Path
from scipy.sparse import hstack
ROOT=Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0,str(ROOT/"src"))
from preprocess import clean_text, load_subword_tokenizer, bpe_tokenize, tokenize_text
from ner_pipeline import word_features, extract_entities
required=["data/ebc_comments_raw_unnormalized.csv","data/ebc_comments_preprocessed.csv","data/ebc_comments_annotated.csv","data/ebc_ner_bio.csv","models/best_hate_speech_model.joblib","models/best_ner_model.joblib","models/amharic_sp.model"]
missing=[x for x in required if not (ROOT/x).exists()]
assert not missing, f"Missing artifacts: {missing}"
bundle=joblib.load(ROOT/"models/best_hate_speech_model.joblib")
tok=load_subword_tokenizer(bundle["bpe_path"])
assert tok is not None, "SentencePiece model could not be loaded"
text=clean_text("ኢትዮጵያ ሰላም ትፈልጋለች")
bpe=bpe_tokenize(text,tok)
X=hstack([bundle["word_char_vec"].transform([text]),bundle["bpe_vec"].transform([bpe])]).tocsr()
pred=int(bundle["model"].predict(X)[0])
assert pred in (0,1)
ner=joblib.load(ROOT/"models/best_ner_model.joblib")
tokens=tokenize_text("አብይ አህመድ በኢትዮጵያ")
feats=[word_features(tokens,i) for i in range(len(tokens))]
tags=list(ner["model"].predict(ner["vectorizer"].transform(feats)))
entities=extract_entities(tokens,tags)
print({"classifier_prediction":pred,"classifier_name":bundle["best_name"],"ner_tags":tags,"ner_entities":entities,"status":"PASS"})
