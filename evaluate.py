import matplotlib.pyplot as plt
import pandas as pd
from scipy.stats import pearsonr, spearmanr

from data import load_pairs
from tfidf_sim import tfidf_scores
from w2v_sim import batch_w2v_sim

METHODS = {
    "TF-IDF": lambda pairs, lang: tfidf_scores(pairs, lang, "basic"),
    "TF-IDF - stopwords": lambda pairs, lang: tfidf_scores(pairs, lang, "clean"),
    "TF-IDF + stemming": lambda pairs, lang: tfidf_scores(pairs, lang, "stem"),
    "Word2Vec mean": lambda pairs, lang: batch_w2v_sim(
        list(pairs.sentence1), list(pairs.sentence2), lang, weighted=False),
    "Word2Vec TF-IDF weighted": lambda pairs, lang: batch_w2v_sim(
        list(pairs.sentence1), list(pairs.sentence2), lang, weighted=True),
}


def _full_methods():
    from sbert_sim import sbert_scores
    return {**METHODS, "Sentence-BERT": lambda pairs, lang: sbert_scores(pairs)}


def evaluate(lang, methods=None):
    if methods is None:
        methods = _full_methods()
    df = load_pairs(f"{lang}-{lang}")
    preds = pd.DataFrame({
        name: f(df, lang) for name, f in methods.items()
    })
    results = pd.DataFrame([
        {"language": lang, "method": m,
         "Pearson": float(pearsonr(preds[m], df.score).statistic),
         "Spearman": float(spearmanr(preds[m], df.score).statistic)}
        for m in preds
    ])
    return preds, results


if __name__ == "__main__":
    results = pd.concat([evaluate(l)[1] for l in ("en", "ar")], ignore_index=True)
    print(results.round(3).to_string(index=False))
    results.to_csv("results.csv", index=False)

    results.pivot(index="method", columns="language", values="Spearman").plot.barh(
        figsize=(8, 4.5), title="Spearman correlation with human scores")
    plt.tight_layout()
    plt.savefig("results.png", dpi=200)
