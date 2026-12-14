from functools import lru_cache

from sklearn.feature_extraction.text import TfidfVectorizer

from data import load_pairs
from preprocess import prep


@lru_cache(maxsize=None)
def vectorizer(lang, mode):
    df = load_pairs(f"{lang}-{lang}")
    corpus = list(df.sentence1) + list(df.sentence2)
    return TfidfVectorizer(analyzer=lambda s: prep(s, lang, mode)).fit(corpus)


def tfidf_sim(s1, s2, lang, mode="basic"):
    X = vectorizer(lang, mode).transform([s1, s2])
    # rows are L2-normalised, so the dot product is the cosine similarity
    return float(X[0].multiply(X[1]).sum())


if __name__ == "__main__":
    for mode in ("basic", "clean", "stem"):
        print(mode, round(tfidf_sim("A man is playing a guitar.",
                                    "A man plays the guitar.", "en", mode), 3))