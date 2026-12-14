from functools import lru_cache

from scipy.stats import spearmanr
from sentence_transformers import SentenceTransformer

from data import load_pairs
from evaluate import METHODS, evaluate

MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


@lru_cache(maxsize=None)
def model():
    return SentenceTransformer(MODEL)


def sbert_sim(s1, s2):
    a, b = model().encode([s1, s2], normalize_embeddings=True)
    return float(a @ b)


@lru_cache(maxsize=1)
def cross_lingual():
    """Return Sentence-BERT's Spearman correlation on English-Arabic pairs."""
    pairs = load_pairs("en-ar")
    scores = [sbert_sim(a, b) for a, b in zip(pairs.sentence1, pairs.sentence2)]
    return float(spearmanr(scores, pairs.score)[0])


ALL_METHODS = {**METHODS, "Sentence-BERT": lambda a, b, l: sbert_sim(a, b)}

if __name__ == "__main__":
    for lang in ("en", "ar"):
        print(evaluate(lang, ALL_METHODS)[1].round(3).to_string(index=False))

    print("en-ar Spearman:", round(cross_lingual(), 3))
