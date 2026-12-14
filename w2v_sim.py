from functools import lru_cache

import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download

from data import load_pairs
from preprocess import normalize_ar, tokenize
from tfidf_sim import vectorizer


def variants(tok):
    return (tok, normalize_ar(tok))


@lru_cache(maxsize=None)
def load_vectors(lang):
    """Keep only the words that appear in our dataset (saves memory)."""
    df = load_pairs(f"{lang}-{lang}")
    toks = [t for s in pd.concat([df.sentence1, df.sentence2]) for t in tokenize(s, lang)]
    needed = {v for t in toks for v in variants(t)}
    name = f"{lang}wiki_20180420_100d"
    path = hf_hub_download(f"Word2vec/wikipedia2vec_{name}", f"{name}.txt")
    vecs = {}
    with open(path, encoding="utf-8", errors="ignore") as f:
        next(f)  # header line
        for line in f:
            word, rest = line.split(" ", 1)
            if word in needed:
                vecs[word] = np.array(rest.split(), dtype=np.float32)
    coverage = sum(any(v in vecs for v in variants(t)) for t in toks) / len(toks)
    return vecs, coverage


def sent_vec(text, lang, weighted=False):
    w2v, _ = load_vectors(lang)
    tfidf = vectorizer(lang, "basic")
    vecs, weights = [], []
    for tok in tokenize(text, lang):
        key = next((v for v in variants(tok) if v in w2v), None)
        if key is None:
            continue  # out-of-vocabulary word
        w = 1.0
        if weighted:
            idx = tfidf.vocabulary_.get(normalize_ar(tok) if lang == "ar" else tok)
            w = tfidf.idf_[idx] if idx is not None else tfidf.idf_.max()
        vecs.append(w2v[key])
        weights.append(w)
    return np.average(vecs, axis=0, weights=weights) if vecs else np.zeros(100)


def cosine(a, b):
    n = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / n) if n else 0.0


def w2v_sim(s1, s2, lang, weighted=False):
    return cosine(sent_vec(s1, lang, weighted), sent_vec(s2, lang, weighted))


if __name__ == "__main__":
    # This loader only knows words that occur in the dataset
    print(w2v_sim("A man is playing a guitar.", "A person plays music.", "en"))
    for lang in ("en", "ar"):
        print(lang, f"coverage: {load_vectors(lang)[1]:.1%}")