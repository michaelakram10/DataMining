from functools import lru_cache

from datasets import load_dataset

DATASET = "mteb/sts17-crosslingual-sts"


@lru_cache(maxsize=None)
def load_pairs(config):
    """config is 'en-en', 'ar-ar' or 'en-ar'."""
    return load_dataset(DATASET, config, split="test").to_pandas()


if __name__ == "__main__":
    for config in ["en-en", "ar-ar", "en-ar"]:
        df = load_pairs(config)
        print(f"\n=== {config}: {len(df)} pairs ===")
        print(df.score.describe().round(2))
        rows = df.sort_values("score").iloc[[0, len(df) // 2, -1]]
        for _, r in rows.iterrows():
            print(f"\nscore {r.score:.1f}\n  A: {r.sentence1}\n  B: {r.sentence2}")