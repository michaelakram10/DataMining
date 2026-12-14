from data import load_pairs
from evaluate import evaluate
from sbert_sim import ALL_METHODS


def worst_pairs(lang, method, n=5):
    preds, _ = evaluate(lang, {method: ALL_METHODS[method]})
    df = load_pairs(f"{lang}-{lang}").copy()
    df["model"] = preds[method].values
    df["gap"] = df.model.rank(pct=True) - df.score.rank(pct=True)
    idx = df.gap.abs().sort_values(ascending=False).index[:n]
    return df.loc[idx, ["sentence1", "sentence2", "score", "model", "gap"]]


if __name__ == "__main__":
    for lang in ("en", "ar"):
        for method in ("TF-IDF + stemming", "Word2Vec mean"):
            print(f"\n=== {lang} | {method} ===")
            for _, r in worst_pairs(lang, method).iterrows():
                print(f"human {r.score:.1f} | model {r.model:.2f}\n  {r.sentence1}\n  {r.sentence2}")