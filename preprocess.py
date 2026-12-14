import re

import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from nltk.stem.isri import ISRIStemmer

nltk.download("stopwords", quiet=True)

DIACRITICS = re.compile(r"[\u064B-\u065F\u0670\u0640]")
NEGATIONS = {"en": {"no", "not", "nor"}, "ar": {"لا", "لم", "لن", "ليس", "ما", "غير"}}


def normalize_ar(t):
    t = re.sub("[أإآ]", "ا", t)
    return t.replace("ى", "ي").replace("ة", "ه")


STOP = {
    "en": set(stopwords.words("english")) - NEGATIONS["en"],
    "ar": {normalize_ar(w) for w in set(stopwords.words("arabic")) - NEGATIONS["ar"]},
}
STEM = {"en": PorterStemmer().stem, "ar": ISRIStemmer().stem}


def tokenize(text, lang):
    """Split into words. Punctuation (including ، ؛ ؟) is dropped."""
    if lang == "en":
        return re.findall(r"[a-z0-9]+(?:'[a-z]+)?", text.lower())
    return re.findall(r"[\u0621-\u064A\u0671-\u06D3]+|\d+", DIACRITICS.sub("", text))


def prep(text, lang, mode="basic"):
    """mode: 'basic', 'clean' (no stopwords) or 'stem' (no stopwords + stemming)."""
    toks = tokenize(text, lang)
    if lang == "ar":
        toks = [normalize_ar(t) for t in toks]
    if mode in ("clean", "stem"):
        toks = [t for t in toks if t not in STOP[lang]]
    if mode == "stem":
        toks = [STEM[lang](t) for t in toks]
    return toks


if __name__ == "__main__":
    for text, lang in [("The cats are not playing!", "en"), ("هل الأطفالُ يلعبون في الحديقة؟", "ar")]:
        for mode in ("basic", "clean", "stem"):
            print(lang, mode, prep(text, lang, mode))