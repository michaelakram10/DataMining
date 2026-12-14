from functools import lru_cache
import re

from datasets import load_dataset

DATASET = "mteb/sts17-crosslingual-sts"
TRAIN_DATASET = "silma-ai/silma-arabic-english-sts-dataset-v1.0"
TRAIN_SPLITS = {"ar": "s1_ar_ar", "en": "s2_en_en"}


@lru_cache(maxsize=None)
def load_pairs(config):
    """config is 'en-en', 'ar-ar' or 'en-ar'."""
    return load_dataset(DATASET, config, split="test").to_pandas()


@lru_cache(maxsize=1)
def _training_dataset():
    return load_dataset(TRAIN_DATASET)


def _pair_text(text):
    """Normalize a sentence for exact-pair deduplication and leakage checks."""
    text = str(text).casefold()
    text = re.sub(r"[\u064B-\u065F\u0670\u0640]", "", text)
    return re.sub(r"[^\w]+", " ", text, flags=re.UNICODE).strip()


def _pair_key(row):
    return tuple(sorted((_pair_text(row.sentence1), _pair_text(row.sentence2))))


@lru_cache(maxsize=2)
def load_training_pairs(lang):
    """Load deduplicated bilingual STS training pairs and exclude benchmark overlap."""
    if lang not in TRAIN_SPLITS:
        raise ValueError("Training data is available for 'en' and 'ar'.")

    train = _training_dataset()[TRAIN_SPLITS[lang]].to_pandas()
    test = load_pairs(f"{lang}-{lang}")
    test_keys = {_pair_key(row) for row in test.itertuples(index=False)}
    train = train.copy()
    train["_pair_key"] = [_pair_key(row) for row in train.itertuples(index=False)]
    train = train.drop_duplicates("_pair_key")
    train = train.loc[~train["_pair_key"].isin(test_keys)].copy()
    train.drop(columns="_pair_key", inplace=True)

    # The training corpus is scored from 0 to 1; the SemEval test scores use 0 to 5.
    train["score"] = train.score.astype(float) * 5.0
    if train.empty:
        raise ValueError(f"No leakage-free {lang} training pairs remain after deduplication.")
    return train.reset_index(drop=True)


if __name__ == "__main__":
    for config in ["en-en", "ar-ar", "en-ar"]:
        df = load_pairs(config)
        print(f"\n=== {config}: {len(df)} pairs ===")
        print(df.score.describe().round(2))
        rows = df.sort_values("score").iloc[[0, len(df) // 2, -1]]
        for _, r in rows.iterrows():
            print(f"\nscore {r.score:.1f}\n  A: {r.sentence1}\n  B: {r.sentence2}")
