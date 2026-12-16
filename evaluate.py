import matplotlib.pyplot as plt
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error

from data import load_pairs
from tfidf_sim import tfidf_sim, tfidf_scores
from w2v_sim import w2v_sim, batch_w2v_sim

METHODS = {
    "TF-IDF": lambda a, b, l: tfidf_sim(a, b, l, "basic"),
    "TF-IDF - stopwords": lambda a, b, l: tfidf_sim(a, b, l, "clean"),
    "TF-IDF + stemming": lambda a, b, l: tfidf_sim(a, b, l, "stem"),
    "Word2Vec mean": lambda a, b, l: w2v_sim(a, b, l),
}


def _batch_methods():
    from sbert_sim import sbert_scores
    from ft_sim import ft_scores
    return {
        "TF-IDF": lambda pairs, lang: tfidf_scores(pairs, lang, "basic"),
        "TF-IDF - stopwords": lambda pairs, lang: tfidf_scores(pairs, lang, "clean"),
        "TF-IDF + stemming": lambda pairs, lang: tfidf_scores(pairs, lang, "stem"),
        "Word2Vec mean": lambda pairs, lang: batch_w2v_sim(
            list(pairs.sentence1), list(pairs.sentence2), lang),
        "Sentence-BERT": lambda pairs, lang: sbert_scores(pairs),
        "Finetuned Sentence-BERT": lambda pairs, lang: ft_scores(
    list(pairs.sentence1), list(pairs.sentence2)
),

    }


def evaluate(lang, methods=None):
    if methods is None:
        methods = _batch_methods()
    df = load_pairs(f"{lang}-{lang}")
    preds = pd.DataFrame({
        name: f(df, lang) for name, f in methods.items()
    })
    results = pd.DataFrame([
        {"language": lang, "method": m,
         "Pearson": float(pearsonr(preds[m], df.score).statistic),
         "Spearman": float(spearmanr(preds[m], df.score).statistic),
         "MAE": float(mean_absolute_error(df.score, preds[m])),
         "MSE": float(mean_squared_error(df.score, preds[m])),
         "Accuracy": float((abs(preds[m] - df.score) <= 0.5).mean())}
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
