"""Multilingual, code-mixed text preprocessing and metadata feature extraction.

Handles English, Hinglish, transliterated Tamil, transliterated Marathi,
SMS abbreviations, typos, emojis, call-centre transcripts, and staff jargon
(e.g., frzr, OOS, FEFO, GRN, AMC, POS) without stripping critical cues.
"""
from __future__ import annotations

import re
from typing import Iterable, Optional

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin

from FULL_CODE.utils.config import CHANNELS

_RE_REDACT = re.compile(r"\[(redacted|phone|order|bill|inaudible)\]", re.I)
_RE_REPEAT_CHAR = re.compile(r"([a-zA-Z])\1{2,}")
_RE_URL = re.compile(r"https?://\S+|www\.\S+", re.I)
_RE_MULTI_WS = re.compile(r"\s+")

_POS_EMOJI_RE = re.compile(r"[🔥❤️😍👍😊🙌👌💯🎉✨🥳🤩👏💚]")
_NEG_EMOJI_RE = re.compile(r"[😡🤬😤😠😢😭👎💔😒🙄🤢🤮😞😔😩😫]")

_TIME_CUE_RE = re.compile(
    r"\b(monday|tuesday|wednesday|thursday|friday|saturday|sunday|mon|tue|wed|thu|fri|sat|sun|"
    r"yesterday|yday|kal|innaiku|nethu|today|aaj|parso|parson|last week|pichle|pona|morn|evening|"
    r"shaam|subah|dopahar|raat|night|afternoon|shift [abc]|peak|closing|opening|\d+\s*(am|pm|min|mins|hr|hrs|hour|hours|din|days|divas))\b",
    re.I,
)
_PLACE_CUE_RE = re.compile(
    r"\b(aisle\s*\d*|counter\s*\d*|ctr\s*\d*|till\s*\d*|section|shelf|rack|bakery|dairy|meat|fish|hot food|"
    r"frozen|frzr|chiller|f&v|produce|staples|billing|checkout|entrance|exit|parking|washroom|toilet|godown|lift|escalator)\b",
    re.I,
)
_SPECIFIC_REF_RE = re.compile(
    r"(\[redacted\]|\[phone\]|\brs\.?\s*\d+|\b\d+\s*(rs|rupees|inr)\b|bill\s*(no|number)|order\s*(no|number|id)|"
    r"invoice|receipt|upi|otp|saffron\s+(select|kitchen)\s+[a-z]+)",
    re.I,
)
_CRITICAL_HARM_RE = re.compile(
    r"\b(hospital|poison|poisoning|injur\w*|stitch\w*|doctor|allergic|allergy|reaction|rash\w*|"
    r"sick|illness|infect\w*|stomach\s*(upset|pain|infection)|pot\s*bighad\w*|potala|beemar\w*|"
    r"vaanthi|vomit\w*|ulti|aajari|assault\w*|molest\w*|threat\w*|slap\w*|hit\s+my|fell\s+on|"
    r"haath\s*pakad|dhakka|chheen|pushed|shoved|electric\s*shock|sparking|fire\s*hazard|"
    r"does\s+not\s+declare|not\s+declared|nahi\s+likha|kuthech\s+lihilla\s+nahi|declare\s+e?\s+pannala|"
    r"not\s+listed\s+on\s+(the\s+)?label)\b",
    re.I,
)
_HIGH_IMPACT_RE = re.compile(
    r"\b(repeatedly|third\s+time|second\s+time|3rd\s+time|2nd\s+time|multiple\s+times|every\s+day|"
    r"always|again\s+and\s+again|haar\s+baar|baar\s+baar|urgent|immediate\w*|imminent|dangerous|"
    r"serious|unacceptable|refund\s+pending|weeks|10\s+days|12\s+days|lost\s+rs)\b",
    re.I,
)
_MINOR_CUE_RE = re.compile(
    r"\b(minor|small\s+thing|chhoti\s+si\s+baat|otherwise\s+okay|otherwise\s+ok|fyi|just\s+a\s+note|just\s+letting)\b",
    re.I,
)

# Common SMS/staff shorthand expansions appended alongside original tokens (never replacing them)
_JARGON_EXPANSIONS = {
    "frzr": "freezer",
    "oos": "out of stock",
    "fefo": "expiry fefo",
    "grn": "goods receipt",
    "amc": "maintenance contract",
    "pos": "billing counter pos",
    "f&v": "fruits vegetables produce",
    "sm": "store manager",
    "cust": "customer",
    "pkt": "packet",
    "pkts": "packets",
    "yday": "yesterday",
    "evng": "evening",
    "morn": "morning",
    "pls": "please",
    "plz": "please",
    "msg": "message",
    "qty": "quantity",
    "wt": "weight",
    "q": "queue",
}


def normalize_text(text: str) -> str:
    """Normalize noisy code-mixed text while preserving operational cues and emojis."""
    s = str(text or "")
    pos_cnt = len(_POS_EMOJI_RE.findall(s))
    neg_cnt = len(_NEG_EMOJI_RE.findall(s))
    has_exclaim = "!" in s
    has_question = "?" in s
    letters = [c for c in s if c.isalpha()]
    upper_ratio = (sum(1 for c in letters if c.isupper()) / len(letters)) if len(letters) >= 8 else 0.0

    s = _RE_URL.sub(" __url__ ", s)
    s = _RE_REDACT.sub(lambda m: f" __{m.group(1).lower()}__ ", s)
    s = s.lower()
    # Collapse 3+ repeated letters (e.g., beemarrrr -> beemarr, uselessss -> useless)
    s = _RE_REPEAT_CHAR.sub(r"\1\1", s)
    # Keep alphanumeric, spaces, and meaningful punctuation separated
    s = re.sub(r"([!?/&-])", r" \1 ", s)
    s = re.sub(r"[^\w\s!?/__]", " ", s)
    s = _RE_MULTI_WS.sub(" ", s).strip()

    # Append canonical expansions for shorthand tokens without removing original tokens
    tokens = s.split()
    extras: list[str] = []
    for tok in tokens:
        if tok in _JARGON_EXPANSIONS:
            extras.append(_JARGON_EXPANSIONS[tok])
    if pos_cnt:
        extras.append("__pos_emoji__")
    if neg_cnt:
        extras.append("__neg_emoji__")
    if has_exclaim:
        extras.append("__exclaim__")
    if has_question:
        extras.append("__question__")
    if upper_ratio > 0.65:
        extras.append("__allcaps__")

    if extras:
        return f"{s} {' '.join(extras)}".strip()
    return s


def canonical_text_key(text: str) -> str:
    """Normalized key used for duplicate-safe cross-validation grouping."""
    s = re.sub(r"\s+", " ", str(text or "").lower().strip())
    return s


def extract_meta_features(
    df: pd.DataFrame,
    localities: Optional[Iterable[str]] = None,
) -> np.ndarray:
    """Build dense numeric metadata & linguistic cue matrix for classification."""
    loc_list = [str(l).lower() for l in (localities or []) if str(l).strip()]
    texts = df["text"].fillna("").astype(str).tolist()
    channels = df["channel"].fillna("").astype(str).tolist()
    stores = df["store_id"].fillna("").astype(str).str.strip().tolist()
    ratings = pd.to_numeric(df.get("rating", pd.Series([""] * len(df))), errors="coerce").to_numpy()

    n = len(df)
    # 4 channel one-hots + 15 engineered numeric/cue features = 19 features
    feats = np.zeros((n, len(CHANNELS) + 15), dtype=np.float32)

    ch_idx = {c: i for i, c in enumerate(CHANNELS)}
    for i in range(n):
        c = channels[i]
        if c in ch_idx:
            feats[i, ch_idx[c]] = 1.0

        r = ratings[i]
        has_r = 0.0 if np.isnan(r) else 1.0
        r_norm = (float(r) - 3.0) / 2.0 if has_r else 0.0

        txt = texts[i]
        tl = txt.lower()
        char_len = np.log1p(len(txt)) / 6.0
        word_len = np.log1p(len(txt.split())) / 4.5
        letters = [ch for ch in txt if ch.isalpha()]
        upper_r = (sum(1 for ch in letters if ch.isupper()) / len(letters)) if len(letters) >= 8 else 0.0

        has_sid = 1.0 if stores[i] else 0.0
        has_loc = 1.0 if (not has_sid and any(loc in tl for loc in loc_list)) else 0.0
        has_routable_store = 1.0 if (has_sid or has_loc) else 0.0

        pos_e = min(1.0, len(_POS_EMOJI_RE.findall(txt)) / 2.0)
        neg_e = min(1.0, len(_NEG_EMOJI_RE.findall(txt)) / 2.0)
        has_time = 1.0 if _TIME_CUE_RE.search(txt) else 0.0
        has_place = 1.0 if _PLACE_CUE_RE.search(txt) else 0.0
        has_ref = 1.0 if _SPECIFIC_REF_RE.search(txt) else 0.0
        has_crit = 1.0 if _CRITICAL_HARM_RE.search(txt) else 0.0
        has_high = 1.0 if _HIGH_IMPACT_RE.search(txt) else 0.0
        has_minor = 1.0 if _MINOR_CUE_RE.search(txt) else 0.0

        off = len(CHANNELS)
        feats[i, off : off + 15] = [
            has_r,
            r_norm,
            char_len,
            word_len,
            upper_r,
            has_sid,
            has_loc,
            has_routable_store,
            pos_e,
            neg_e,
            has_time,
            has_place,
            has_ref,
            has_crit,
            has_high - has_minor,
        ]
    return feats


class TextNormalizer(BaseEstimator, TransformerMixin):
    """Sklearn-compatible transformer converting DataFrame or text series to normalized strings."""

    def __init__(self, include_channel_token: bool = True):
        self.include_channel_token = include_channel_token

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        if isinstance(X, pd.DataFrame):
            texts = X["text"].fillna("").astype(str).tolist()
            if self.include_channel_token and "channel" in X.columns:
                chans = X["channel"].fillna("").astype(str).tolist()
                return [f"__ch_{c}__ {normalize_text(t)}" for c, t in zip(chans, texts)]
            return [normalize_text(t) for t in texts]
        return [normalize_text(t) for t in X]


class MetaFeatureExtractor(BaseEstimator, TransformerMixin):
    """Sklearn-compatible sparse feature transformer for channel, rating, and specificity cues."""

    def __init__(self, localities: Optional[list[str]] = None):
        self.localities = localities or []

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        if not isinstance(X, pd.DataFrame):
            raise TypeError("MetaFeatureExtractor expects a pandas DataFrame.")
        arr = extract_meta_features(X, localities=self.localities)
        return sparse.csr_matrix(arr)
