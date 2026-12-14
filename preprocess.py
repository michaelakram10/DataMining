import re

from functools import lru_cache

import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from nltk.stem.isri import ISRIStemmer

DIACRITICS = re.compile(r"[\u064B-\u065F\u0670\u0640]")
NEGATIONS = {
    "en": {"no", "not", "nor"},
    "ar": {"\u0644\u0627", "\u0644\u0645", "\u0644\u0646", "\u0644\u064a\u0633", "\u0645\u0627", "\u063a\u064a\u0631"},
}


def normalize_ar(t):
    t = re.sub("[\u0623\u0625\u0622]", "\u0627", t)
    return t.replace("\u0649", "\u064a").replace("\u0629", "\u0647")


STEM = {"en": PorterStemmer().stem, "ar": ISRIStemmer().stem}


@lru_cache(maxsize=1)
def stop_words():
    """Load language stopwords only when a cleaned/stemmed vectorizer is used."""
    nltk.download("stopwords", quiet=True)
    return {
        "en": set(stopwords.words("english")) - NEGATIONS["en"],
        "ar": {normalize_ar(w) for w in set(stopwords.words("arabic")) - NEGATIONS["ar"]},
    }


def tokenize(text, lang):
    """Split into words. Punctuation is dropped."""
    if lang == "en":
        return re.findall(r"[a-z0-9]+(?:'[a-z]+)?", text.lower())
    return re.findall(r"[\u0621-\u064A\u0671-\u06D3]+|\d+", DIACRITICS.sub("", text))


def prep(text, lang, mode="basic"):
    """mode: 'basic', 'clean' (no stopwords) or 'stem' (no stopwords + stemming)."""
    toks = tokenize(text, lang)
    if lang == "ar":
        toks = [normalize_ar(t) for t in toks]
    if mode in ("clean", "stem"):
        toks = [t for t in toks if t not in stop_words()[lang]]
    if mode == "stem":
        toks = [STEM[lang](t) for t in toks]
    return toks


if __name__ == "__main__":
    arabic_example = "\u0647\u0644 \u0627\u0644\u0623\u0637\u0641\u0627\u0644\u064f \u064a\u0644\u0639\u0628\u0648\u0646 \u0641\u064a \u0627\u0644\u062d\u062f\u064a\u0642\u0629\u061f"
    for text, lang in [("The cats are not playing!", "en"), (arabic_example, "ar")]:
        for mode in ("basic", "clean", "stem"):
            print(lang, mode, prep(text, lang, mode))
