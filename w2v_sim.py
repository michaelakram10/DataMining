from functools import lru_cache

import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download

from data import load_pairs, load_training_pairs
from preprocess import normalize_ar, tokenize
from tfidf_sim import vectorizer


def variants(tok):
    return (tok, normalize_ar(tok))


@lru_cache(maxsize=None)
def load_vectors(lang, extra=200_000):
    """Load dataset words and frequent vectors for nearest-neighbor search."""
    df = pd.concat([load_pairs(f"{lang}-{lang}"), load_training_pairs(lang)], ignore_index=True)
    toks = [t for s in pd.concat([df.sentence1, df.sentence2]) for t in tokenize(s, lang)]
    needed = {v for t in toks for v in variants(t)}
    name = f"{lang}wiki_20180420_100d"
    path = hf_hub_download(f"Word2vec/wikipedia2vec_{name}", f"{name}.txt")
    vecs, kept = {}, 0
    with open(path, encoding="utf-8", errors="ignore") as f:
        next(f)  # header line
        for line in f:
            if line.startswith("ENTITY/"):
                continue
            word, rest = line.split(" ", 1)
            if word in needed or kept < extra:
                vecs[word] = np.array(rest.split(), dtype=np.float32)
                kept += 1
    coverage = sum(any(v in vecs for v in variants(t)) for t in toks) / len(toks)
    return vecs, coverage


def _tok_weight(tok, lang, w2v, tfidf, idf, vocab, max_idf):
    key = next((v for v in variants(tok) if v in w2v), None)
    if key is None:
        return None, 1.0
    w = 1.0
    if tfidf is not None:
        lookup = normalize_ar(tok) if lang == "ar" else tok
        idx = vocab.get(lookup)
        w = float(idf[idx]) if idx is not None else float(max_idf)
    return key, w


def batch_sent_vecs(texts, lang, weighted=False):
    """Encode many texts into sentence vectors at once."""
    w2v, _ = load_vectors(lang)
    tfidf = vectorizer(lang, "basic") if weighted else None
    idf = tfidf.idf_ if tfidf is not None else None
    vocab = tfidf.vocabulary_ if tfidf is not None else {}
    max_idf = float(tfidf.idf_.max()) if tfidf is not None else 1.0

    out = []
    for text in texts:
        vecs, weights = [], []
        for tok in tokenize(text, lang):
            key, w = _tok_weight(tok, lang, w2v, tfidf, idf, vocab, max_idf)
            if key is None:
                continue
            vecs.append(w2v[key])
            weights.append(w)
        if vecs:
            out.append(np.average(np.stack(vecs), axis=0, weights=np.asarray(weights, dtype=np.float32)))
        else:
            out.append(np.zeros(100, dtype=np.float32))
    return np.stack(out)


def batch_w2v_sim(s1_list, s2_list, lang, weighted=False):
    """Cosine similarity for many sentence pairs in one batched pass."""
    v1 = batch_sent_vecs(s1_list, lang, weighted)
    v2 = batch_sent_vecs(s2_list, lang, weighted)
    n1 = np.linalg.norm(v1, axis=1)
    n2 = np.linalg.norm(v2, axis=1)
    denom = n1 * n2
    denom = np.where(denom == 0, 1.0, denom)
    return ((v1 * v2).sum(axis=1) / denom).astype(float)


def cosine(a, b):
    n = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / n) if n else 0.0


def w2v_sim(s1, s2, lang, weighted=False):
    return cosine(batch_sent_vecs([s1], lang, weighted)[0], batch_sent_vecs([s2], lang, weighted)[0])


@lru_cache(maxsize=None)
def word_matrix(lang):
    """Return normalized word vectors for cosine nearest-neighbor lookup."""
    words, vectors = [], []
    for word, vector in load_vectors(lang)[0].items():
        norm = np.linalg.norm(vector)
        if norm:
            words.append(word)
            vectors.append(vector / norm)
    return words, np.stack(vectors)


def neighbours(word, lang, k=8):
    """Return the k nearest in-vocabulary words and their cosine scores."""
    vecs, _ = load_vectors(lang)
    key = next((v for v in variants(word.strip().lower()) if v in vecs), None)
    if key is None:
        return None
    words, matrix = word_matrix(lang)
    scores = matrix @ (vecs[key] / (np.linalg.norm(vecs[key]) + 1e-9))
    indices = [i for i in np.argsort(-scores) if words[i] != key][:k]
    return pd.DataFrame({
        "word": [words[i] for i in indices],
        "similarity": [float(scores[i]) for i in indices],
    })


if __name__ == "__main__":
    print(w2v_sim("A man is playing a guitar.", "A person plays music.", "en"))
    for lang in ("en", "ar"):
        print(lang, f"coverage: {load_vectors(lang)[1]:.1%}")
