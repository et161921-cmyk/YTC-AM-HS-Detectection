"""
Modern Amharic & Multilingual YouTube Comment Preprocessing, PII Anonymizer,
and Hugging Face BPE Subword Tokenization.

Includes:
- Unicode NFKC normalization & zero-width character stripping
- PII detection and masking (phone numbers, emails, URLs, @mentions)
- Ethiopic (Amharic) homophone normalization
- Word tokenization & Amharic/English stopword removal
- Hugging Face BPE subword tokenizer training & inference
"""

import io
import os
import re
import unicodedata
from typing import Dict, List, Optional, Tuple
import pandas as pd
import sentencepiece as spm

# Common Amharic & English stopwords (negation words like አይ, አል, የለም, not, no are intentionally EXCLUDED)
AMHARIC_STOPWORDS = {
    "ነው", "ናቸው", "ነበር", "ነበሩ", "ነኝ", "ነህ", "ነሽ", "ነን", "ናት",
    "እና", "ግን", "ነገር", "ወይም", "ወይስ", "እንዲሁም", "ስለዚህ", "ምክንያቱም",
    "ላይ", "ውስጥ", "ወደ", "ከ", "በ", "ለ", "የ", "ስለ", "እንደ", "ጋር", "እስከ",
    "ይህ", "ይሄ", "ያ", "እዚህ", "እዚያ", "ሁሉ", "ምን", "ማን", "የት", "መቼ", "እንዴት",
    "እኔ", "አንተ", "አንቺ", "እሱ", "እሷ", "እኛ", "እናንተ", "እነሱ", "እርሶ",
    "አለ", "አሉ", "ሆነ", "ሆኖ", "ሲሆን", "ቢሆን", "ብቻ", "ደግሞ", "እኮ", "አዎ",
}

ENGLISH_STOPWORDS = {
    "the", "a", "an", "and", "or", "but", "is", "are", "was", "were", "be", "been",
    "to", "of", "in", "on", "at", "for", "with", "by", "from", "as", "it", "this",
    "that", "these", "those", "he", "she", "they", "we", "you", "i", "my", "your",
    "his", "her", "their", "our", "do", "does", "did", "will", "would", "can", "could",
    "so", "if", "about", "what", "which", "who", "when", "where",
}

STOPWORDS = AMHARIC_STOPWORDS | ENGLISH_STOPWORDS

# Amharic homophone character normalization map (standard Ethiopic normalization)
_HOMOPHONE_MAP = str.maketrans({
    # ሐ / ኀ -> ሀ family
    "ሐ": "ሀ", "ሑ": "ሁ", "ሒ": "ሂ", "ሓ": "ሃ", "ሔ": "ሄ", "ሕ": "ህ", "ሖ": "ሆ",
    "ኀ": "ሀ", "ኁ": "ሁ", "ኂ": "ሂ", "ኃ": "ሃ", "ኄ": "ሄ", "ኅ": "ህ", "ኾ": "ሆ",
    # ሠ -> ሰ family
    "ሠ": "ሰ", "ሡ": "ሱ", "ሢ": "ሲ", "ሣ": "ሳ", "ሤ": "ሴ", "ሥ": "ስ", "ሦ": "ሶ",
    # ዐ -> አ family
    "ዐ": "አ", "ዑ": "ኡ", "ዒ": "ኢ", "ዓ": "ኣ", "ዔ": "ኤ", "ዕ": "እ", "ዖ": "ኦ",
    # ፀ -> ጸ family
    "ፀ": "ጸ", "ፁ": "ጹ", "ፂ": "ጺ", "ፃ": "ጻ", "ፄ": "ጼ", "ፅ": "ጽ", "ፆ": "ጾ",
})

PHONE_RE = re.compile(r"(?:\+?251[-\s]?|0)(?:9|7)\d(?:[-\s]?\d){7}\b|\b\d{10,13}\b")
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
URL_RE = re.compile(r"https?://\S+|www\.\S+")
MENTION_RE = re.compile(r"@[A-Za-z0-9_.-]+")

DEFAULT_BPE_PATH = "models/amharic_sp.model"


def anonymize_text(text: str) -> Tuple[str, Dict[str, int]]:
    """Mask PII (phones, emails, URLs, @mentions) and return (anonymized_text, counts)."""
    if not isinstance(text, str):
        return "", {"phone": 0, "email": 0, "url": 0, "mention": 0}

    counts = {"phone": 0, "email": 0, "url": 0, "mention": 0}
    text, counts["url"] = URL_RE.subn(" [URL] ", text)
    text, counts["email"] = EMAIL_RE.subn(" [EMAIL] ", text)
    text, counts["phone"] = PHONE_RE.subn(" [PHONE] ", text)
    text, counts["mention"] = MENTION_RE.subn(" [USER] ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text, counts


HTML_TAG_RE = re.compile(r"<[^>]+>")


def clean_raw_formatting(text: str) -> str:
    """Step 4A: Remove HTML tags, repeated spaces, and formatting while preserving emojis & punctuation."""
    if not isinstance(text, str):
        return ""
    text = HTML_TAG_RE.sub(" ", text)
    anon_text, _ = anonymize_text(text)
    # Remove invisible control characters while keeping emojis, Ethiopic, Latin, digits, and punctuation
    anon_text = re.sub(r"[\x00-\x1f\x7f-\x9f]", " ", anon_text)
    return re.sub(r"\s+", " ", anon_text).strip()


def normalize_amharic(text: str) -> str:
    """Step 4B: Apply Unicode NFKC normalization and Ethiopic homophone mapping while preserving Ethiopic script."""
    if not isinstance(text, str):
        return ""
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"[\u200B-\u200D\uFEFF]", "", text)
    text = text.translate(_HOMOPHONE_MAP)
    return re.sub(r"\s+", " ", text).strip()


def tokenize_text(text: str) -> List[str]:
    """Step 4C: Divide text into word/punctuation/emoji tokens."""
    if not isinstance(text, str):
        return []
    # Separate Ethiopic/ASCII punctuation marks so words and punctuation/emojis tokenize cleanly
    spaced = re.sub(r"([\u1361-\u1368!?.,:;()\"'])", r" \1 ", text)
    return [tok for tok in spaced.split() if tok]


def remove_stopwords(tokens: List[str]) -> List[str]:
    """Step 4D: Carefully remove non-negation stopwords while keeping negation words & PII tags."""
    return [tok for tok in tokens if tok.lower() not in STOPWORDS]


def clean_text(text: str, drop_stopwords: bool = False) -> str:
    """Step 4 pipeline: Clean formatting, normalize Unicode & Amharic homophones, tokenize, and optionally drop non-negation stopwords."""
    cleaned_fmt = clean_raw_formatting(text)
    norm_text = normalize_amharic(cleaned_fmt)
    tokens = tokenize_text(norm_text)
    if drop_stopwords:
        tokens = remove_stopwords(tokens)
    return " ".join(tokens)


def train_subword_tokenizer(
    texts: List[str],
    save_path: str = DEFAULT_BPE_PATH,
    vocab_size: int = 3000,
) -> spm.SentencePieceProcessor:
    """Train a SentencePiece Unigram subword tokenizer on normalized Amharic/English texts."""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    model_prefix = save_path[:-6] if save_path.endswith(".model") else save_path
    corpus_buf = io.StringIO("\n".join(t for t in texts if isinstance(t, str) and t.strip()))
    # Train in-memory via sentence_iterator
    non_empty = [t for t in texts if isinstance(t, str) and t.strip()]
    spm.SentencePieceTrainer.train(
        sentence_iterator=iter(non_empty),
        model_prefix=model_prefix,
        vocab_size=vocab_size,
        model_type="unigram",
        character_coverage=0.9995,
        user_defined_symbols=["[PHONE]", "[EMAIL]", "[URL]", "[USER]"],
        minloglevel=2,
    )
    sp = spm.SentencePieceProcessor()
    sp.load(f"{model_prefix}.model")
    return sp


def load_subword_tokenizer(path: str = DEFAULT_BPE_PATH) -> Optional[spm.SentencePieceProcessor]:
    """Load SentencePiece model, accepting paths serialized on Windows or POSIX."""
    candidates = [str(path), str(path).replace("\\", os.sep), str(path).replace("/", os.sep)]
    for candidate in candidates:
        if os.path.exists(candidate):
            sp = spm.SentencePieceProcessor()
            sp.load(candidate)
            return sp
    return None


def bpe_tokenize(text: str, tokenizer: spm.SentencePieceProcessor) -> str:
    """Encode normalized text into space-separated SentencePiece subword tokens."""
    if not isinstance(text, str) or not text.strip():
        return ""
    return " ".join(tokenizer.encode(text, out_type=str))


def scan_dataset_pii(df: pd.DataFrame, text_col: str = "comment") -> Dict[str, int]:
    """Scan a DataFrame column for PII occurrences and return total counts per type."""
    totals = {"phone": 0, "email": 0, "url": 0, "mention": 0, "rows_with_pii": 0}
    for raw in df[text_col].fillna(""):
        _, counts = anonymize_text(str(raw))
        if any(v > 0 for v in counts.values()):
            totals["rows_with_pii"] += 1
        for k, v in counts.items():
            totals[k] += v
    return totals
