import matplotlib.pyplot as plt
import pandas as pd
from scipy.stats import pearsonr, spearmanr

from data import load_pairs
from tfidf_sim import tfidf_sim
from w2v_sim import w2v_sim

METHODS = {
    "TF-IDF": lambda a, b, l: tfidf_sim(a, b, l, "basic"),
    "TF-IDF - stopwords": lambda a, b, l: tfidf_sim(a, b, l, "clean"),
    "TF-IDF + stemming": lambda a, b, l: tfidf_sim(a, b, l, "stem"),
    "Word2Vec mean": lambda a, b, l: w2v_sim(a, b, l),
    "Word2Vec TF-IDF weighted": lambda a, b, l: w2v_sim(a, b, l, weighted=True),
}


def evaluate(lang, methods=METHODS):
    df = load_pairs(f"{lang}-{lang}")
    preds = pd.DataFrame({
        name: [f(a, b, lang) for a, b in zip(df.sentence1, df.sentence2)]
        for name, f in methods.items()
    })
    results = pd.DataFrame([
        {"language": lang, "method": m,
         "Pearson": pearsonr(preds[m], df.score)[0],
         "Spearman": spearmanr(preds[m], df.score)[0]}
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