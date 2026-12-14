from data import load_pairs
from evaluate import _batch_methods


def worst_pairs(lang, method, n=5):
    df = load_pairs(f"{lang}-{lang}").copy()
    scorers = _batch_methods()
    if method not in scorers:
        raise ValueError(f"Unknown evaluation method: {method}")
    df["model"] = scorers[method](df, lang)
    df["gap"] = df.model.rank(pct=True) - df.score.rank(pct=True)
    idx = df.gap.abs().sort_values(ascending=False).index[:n]
    return df.loc[idx, ["sentence1", "sentence2", "score", "model", "gap"]]


if __name__ == "__main__":
    for lang in ("en", "ar"):
        for method in ("TF-IDF + stemming", "Word2Vec mean"):
            print(f"\n=== {lang} | {method} ===")
            for _, r in worst_pairs(lang, method).iterrows():
                print(f"human {r.score:.1f} | model {r.model:.2f}\n  {r.sentence1}\n  {r.sentence2}")
