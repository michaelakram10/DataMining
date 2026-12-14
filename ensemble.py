"""Supervised score ensemble trained on separate bilingual STS data."""
from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge

from data import load_pairs, load_training_pairs
from sbert_sim import sbert_scores
from tfidf_sim import tfidf_scores
from w2v_sim import w2v_sim

FEATURES = [
    "TF-IDF",
    "TF-IDF - stopwords",
    "TF-IDF + stemming",
    "Word2Vec mean",
    "Word2Vec TF-IDF weighted",
    "Sentence-BERT",
]


def feature_frame(pairs, lang):
    """Calculate the same six model scores for a collection of sentence pairs."""
    features = {
        "TF-IDF": tfidf_scores(pairs, lang, "basic"),
        "TF-IDF - stopwords": tfidf_scores(pairs, lang, "clean"),
        "TF-IDF + stemming": tfidf_scores(pairs, lang, "stem"),
        "Word2Vec mean": [w2v_sim(a, b, lang) for a, b in zip(pairs.sentence1, pairs.sentence2)],
        "Word2Vec TF-IDF weighted": [
            w2v_sim(a, b, lang, weighted=True)
            for a, b in zip(pairs.sentence1, pairs.sentence2)
        ],
        "Sentence-BERT": sbert_scores(pairs),
    }
    return pd.DataFrame(features, columns=FEATURES)


def _spearman_score(estimator, X, y):
    return float(spearmanr(y, estimator.predict(X)).statistic)


def _candidates():
    return {
        "Ridge regression": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        "Random forest": RandomForestRegressor(
            n_estimators=160, min_samples_leaf=3, max_features=1.0,
            n_jobs=-1, random_state=42,
        ),
        "Extra trees": ExtraTreesRegressor(
            n_estimators=160, min_samples_leaf=3, max_features=1.0,
            n_jobs=-1, random_state=42,
        ),
        "Gradient boosting": HistGradientBoostingRegressor(
            max_iter=160, max_leaf_nodes=15, l2_regularization=1.0,
            random_state=42,
        ),
    }


@lru_cache(maxsize=2)
def train_ensemble(lang):
    """Choose a meta-regressor by five-fold training CV, then fit all train pairs."""
    train = load_training_pairs(lang)
    X = feature_frame(train, lang)
    y = train.score.to_numpy(dtype=float)
    folds = KFold(n_splits=5, shuffle=True, random_state=42)
    scores = {
        name: float(np.mean(cross_val_score(
            model, X, y, cv=folds, scoring=_spearman_score, n_jobs=1,
        )))
        for name, model in _candidates().items()
    }
    best_name = max(scores, key=scores.get)
    best_model = _candidates()[best_name]
    best_model.fit(X, y)
    return best_model, best_name, scores, len(train)


@lru_cache(maxsize=2)
def benchmark_features(lang):
    return feature_frame(load_pairs(f"{lang}-{lang}"), lang)


def evaluate_baselines(lang):
    """Score the six existing methods against the held-out benchmark."""
    pairs = load_pairs(f"{lang}-{lang}")
    predictions = benchmark_features(lang)
    results = pd.DataFrame([
        {
            "language": lang,
            "method": method,
            "Pearson": float(pearsonr(pairs.score, predictions[method]).statistic),
            "Spearman": float(spearmanr(pairs.score, predictions[method]).statistic),
        }
        for method in FEATURES
    ])
    return predictions, results


def evaluate_ensemble(lang):
    """Return held-out benchmark predictions and Pearson/Spearman metrics."""
    estimator, name, cv_scores, training_count = train_ensemble(lang)
    pairs = load_pairs(f"{lang}-{lang}")
    predictions = np.clip(estimator.predict(benchmark_features(lang)), 0.0, 5.0)
    metrics = {
        "Pearson": float(pearsonr(pairs.score, predictions).statistic),
        "Spearman": float(spearmanr(pairs.score, predictions).statistic),
        "Selected model": name,
        "Training pairs": training_count,
        "CV scores": cv_scores,
    }
    return predictions, metrics


def ensemble_similarity(sentence1, sentence2, lang):
    """Score one same-language pair with the selected learned ensemble."""
    estimator, _, _, _ = train_ensemble(lang)
    pair = pd.DataFrame({"sentence1": [sentence1], "sentence2": [sentence2]})
    features = feature_frame(pair, lang)
    return float(np.clip(estimator.predict(features)[0], 0.0, 5.0))
