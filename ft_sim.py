"""Similarity from the fine-tuned model trained by train_sts.py."""
from pathlib import Path

import streamlit as st
from sentence_transformers import SentenceTransformer

MODEL_DIR = Path(__file__).parent / "sts-ar-en" / "sts-ar-en"
NAME = "Finetuned Sentence-BERT"


@st.cache_resource(show_spinner="Loading the fine-tuned model...")
def load_model():
    if not MODEL_DIR.is_dir():
        raise FileNotFoundError(f"Model folder not found: {MODEL_DIR}")
    return SentenceTransformer(str(MODEL_DIR))


def ft_scores(first, second):
    """Cosine similarity for two equal-length lists of sentences."""
    model = load_model()
    a = model.encode(list(first), normalize_embeddings=True)
    b = model.encode(list(second), normalize_embeddings=True)
    return (a * b).sum(axis=1)


def ft_sim(s1, s2, lang=None):
    return float(ft_scores([s1], [s2])[0])