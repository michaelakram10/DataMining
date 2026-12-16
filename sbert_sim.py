from functools import lru_cache

import numpy as np
from scipy.stats import spearmanr
from sentence_transformers import SentenceTransformer

from data import load_pairs
from evaluate import METHODS, evaluate
from ft_sim import NAME as FT_NAME, ft_scores, ft_sim

MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


@lru_cache(maxsize=None)
def model():
    return SentenceTransformer(MODEL)


def sbert_sim(s1, s2):
    a, b = model().encode([s1, s2], normalize_embeddings=True)
    return float(a @ b)


def sbert_scores(pairs, batch_size=64):
    """Encode paired sentences in batches for efficient model training/evaluation."""
    if len(pairs) == 0:
        return np.array([], dtype=float)
    sentences = [sentence for pair in zip(pairs.sentence1, pairs.sentence2)
                 for sentence in pair]
    embeddings = model().encode(
        sentences, batch_size=batch_size, normalize_embeddings=True,
        show_progress_bar=False,
    )
    paired = embeddings.reshape(-1, 2, embeddings.shape[-1])
    return np.einsum("ij,ij->i", paired[:, 0], paired[:, 1])


@lru_cache(maxsize=1)
def cross_lingual():
    """Return Sentence-BERT's Spearman correlation on English-Arabic pairs."""
    pairs = load_pairs("en-ar")
    scores = sbert_scores(pairs)
    return float(spearmanr(scores, pairs.score)[0])


ALL_METHODS = {**METHODS, "Sentence-BERT": lambda a, b, l: sbert_sim(a, b), FT_NAME: ft_sim}

if __name__ == "__main__":
    for lang in ("en", "ar"):
        print(evaluate(lang)[1].round(3).to_string(index=False))

    print("en-ar Spearman:", round(cross_lingual(), 3))
