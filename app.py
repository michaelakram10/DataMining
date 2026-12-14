"""Sentence similarity in English and Arabic: TF-IDF vs Word2Vec vs Sentence-BERT.

Run with:  streamlit run app.py
"""
import re

import matplotlib.pyplot as plt
import nltk
import numpy as np
import pandas as pd
import streamlit as st
from datasets import load_dataset
from huggingface_hub import hf_hub_download
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from nltk.stem.isri import ISRIStemmer
from scipy.stats import pearsonr, spearmanr
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer

st.set_page_config(page_title="Bilingual Sentence Similarity Lab", page_icon="🧠", layout="wide")

TEAM = [
    "Michael Akram Naeem",
    "Yasser Yasser Mahmoud",
    "Mahgoub hany Mahgoub",
    "Yousef Basem Eldesouky",
    "Mohamed Mohamed Fawzy",
]
dark_mode = st.sidebar.toggle("Dark mode", value=False, key="dark_mode")
palette = {
    "bg": "#101820" if dark_mode else "#f4f8f8",
    "surface": "#182630" if dark_mode else "#ffffff",
    "sidebar": "#131f28" if dark_mode else "#edf4f4",
    "ink": "#eff6f7" if dark_mode else "#182b3a",
    "muted": "#a6bac3" if dark_mode else "#647789",
    "line": "#30434d" if dark_mode else "#e1eaec",
    "accent": "#43c5b5" if dark_mode else "#087e78",
}
# Theme is selected in the app itself, so switching does not depend on the
# operating system or Streamlit's browser-level theme preference.
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
:root {{ color-scheme:{'dark' if dark_mode else 'light'}; --ink:{palette['ink']}; --muted:{palette['muted']}; --surface:{palette['surface']}; --sidebar:{palette['sidebar']}; --line:{palette['line']}; --accent:{palette['accent']}; --bg:{palette['bg']}; }}
html, body, [data-testid="stAppViewContainer"], .stApp {{ background:var(--bg)!important; color:var(--ink)!important; }}
.block-container {{ max-width:1240px; padding-top:2rem; padding-bottom:4rem; }}
h1,h2,h3 {{font-family:'Manrope',sans-serif!important; letter-spacing:-.035em; color:var(--ink)!important;}}
h1 {{font-size:2.45rem!important;}} h2 {{font-size:1.7rem!important;}}
p, label, [data-testid="stMarkdownContainer"], [data-testid="stCaptionContainer"] {{font-family:'DM Sans',sans-serif; color:var(--ink);}}
[data-testid="stSidebar"] {{background:var(--sidebar)!important;border-right:1px solid var(--line);}}
[data-testid="stHeader"] {{background:transparent!important;}}
[data-testid="stMetric"], [data-testid="stVerticalBlockBorderWrapper"] {{background:var(--surface);border:1px solid var(--line);padding:1rem;border-radius:14px;}}
div.stButton>button {{border-radius:10px;border:1px solid var(--line);font-weight:600;background:var(--surface);color:var(--ink);}}
div.stButton>button[kind="primary"] {{background:var(--accent);border-color:var(--accent);color:{'#102328' if dark_mode else '#ffffff'};}}
textarea,input,[data-baseweb="select"] > div {{unicode-bidi:plaintext;text-align:start;background-color:var(--surface)!important;color:var(--ink)!important;border-color:var(--line)!important;}}
[data-testid="stDataFrame"], [data-testid="stTable"] {{border:1px solid var(--line);border-radius:12px;overflow:hidden;}}
[data-testid="stAlert"] {{border-radius:12px;}}
[data-testid="stMarkdownContainer"] a {{color:var(--accent)!important;}}
</style>
""", unsafe_allow_html=True)

LANGS = {"en": "English", "ar": "Arabic"}
DATASET = "mteb/sts17-crosslingual-sts"
SBERT_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
DIACRITICS = re.compile(r"[\u064B-\u065F\u0670\u0640]")
NEGATIONS = {"en": {"no", "not", "nor"}, "ar": {"لا", "لم", "لن", "ليس", "ما", "غير"}}


# ---------- Preprocessing ----------
def normalize_ar(t):
    t = re.sub("[أإآ]", "ا", t)
    return t.replace("ى", "ي").replace("ة", "ه")


def tokenize(text, lang):
    if lang == "en":
        return re.findall(r"[a-z0-9]+(?:'[a-z]+)?", text.lower())
    return re.findall(r"[\u0621-\u064A\u0671-\u06D3]+|\d+", DIACRITICS.sub("", text))


@st.cache_resource
def nlp_tools():
    nltk.download("stopwords", quiet=True)
    stop = {
        "en": set(stopwords.words("english")) - NEGATIONS["en"],
        "ar": {normalize_ar(w) for w in set(stopwords.words("arabic")) - NEGATIONS["ar"]},
    }
    stem = {"en": PorterStemmer().stem, "ar": ISRIStemmer().stem}
    return stop, stem


def prep(text, lang, mode):
    stop, stem = nlp_tools()
    toks = tokenize(text, lang)
    if lang == "ar":
        toks = [normalize_ar(t) for t in toks]
    if mode in ("clean", "stem"):
        toks = [t for t in toks if t not in stop[lang]]
    if mode == "stem":
        toks = [stem[lang](t) for t in toks]
    return toks


# ---------- Data and models (loaded once, then cached) ----------
@st.cache_resource(show_spinner="Loading dataset...")
def load_pairs(config):
    return load_dataset(DATASET, config, split="test").to_pandas()


@st.cache_resource(show_spinner="Fitting TF-IDF...")
def load_tfidf(lang):
    df = load_pairs(f"{lang}-{lang}")
    corpus = list(df.sentence1) + list(df.sentence2)
    return {m: TfidfVectorizer(analyzer=lambda s, m=m: prep(s, lang, m)).fit(corpus)
            for m in ("basic", "clean", "stem")}


def variants(tok):
    return (tok, normalize_ar(tok))


@st.cache_resource(show_spinner="Loading Word2Vec vectors (the first run is slow)...")
def load_vectors(lang, extra=200_000):
    df = load_pairs(f"{lang}-{lang}")
    toks = [t for s in pd.concat([df.sentence1, df.sentence2]) for t in tokenize(s, lang)]
    needed = {v for t in toks for v in variants(t)}
    name = f"{lang}wiki_20180420_100d"
    path = hf_hub_download(f"Word2vec/wikipedia2vec_{name}", f"{name}.txt")
    vecs, kept = {}, 0
    with open(path, encoding="utf-8", errors="ignore") as f:
        next(f)  # header
        for line in f:
            if line.startswith("ENTITY/"):
                continue
            word, rest = line.split(" ", 1)
            if word in needed or kept < extra:
                vecs[word] = np.array(rest.split(), dtype=np.float32)
                kept += 1
    coverage = sum(any(v in vecs for v in variants(t)) for t in toks) / len(toks)
    return vecs, coverage


@st.cache_resource(show_spinner="Loading Sentence-BERT...")
def load_sbert():
    return SentenceTransformer(SBERT_NAME)


# ---------- Similarity ----------
def cosine(a, b):
    n = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / n) if n else 0.0


def tfidf_sim(s1, s2, lang, mode):
    X = load_tfidf(lang)[mode].transform([s1, s2])
    return float(X[0].multiply(X[1]).sum())  # rows are already L2-normalised


def sent_vec(text, lang, weighted):
    w2v, _ = load_vectors(lang)
    tfidf = load_tfidf(lang)["basic"]
    vecs, weights = [], []
    for tok in tokenize(text, lang):
        key = next((v for v in variants(tok) if v in w2v), None)
        if key is None:
            continue
        w = 1.0
        if weighted:
            idx = tfidf.vocabulary_.get(normalize_ar(tok) if lang == "ar" else tok)
            w = tfidf.idf_[idx] if idx is not None else tfidf.idf_.max()
        vecs.append(w2v[key])
        weights.append(w)
    return np.average(vecs, axis=0, weights=weights) if vecs else np.zeros(100)


def sbert_sim(s1, s2):
    a, b = load_sbert().encode([s1, s2], normalize_embeddings=True)
    return float(a @ b)


def all_sims(s1, s2, lang):
    return {
        "TF-IDF": tfidf_sim(s1, s2, lang, "basic"),
        "TF-IDF - stopwords": tfidf_sim(s1, s2, lang, "clean"),
        "TF-IDF + stemming": tfidf_sim(s1, s2, lang, "stem"),
        "Word2Vec mean": cosine(sent_vec(s1, lang, False), sent_vec(s2, lang, False)),
        "Word2Vec TF-IDF weighted": cosine(sent_vec(s1, lang, True), sent_vec(s2, lang, True)),
        "Sentence-BERT": sbert_sim(s1, s2),
    }


@st.cache_data(show_spinner="Scoring all sentence pairs...")
def evaluate(lang):
    df = load_pairs(f"{lang}-{lang}")
    preds = pd.DataFrame([all_sims(a, b, lang) for a, b in zip(df.sentence1, df.sentence2)])
    results = pd.DataFrame([
        {"language": lang, "method": m,
         "Pearson": pearsonr(preds[m], df.score)[0],
         "Spearman": spearmanr(preds[m], df.score)[0]}
        for m in preds
    ])
    return preds, results


@st.cache_data(show_spinner="Scoring English-Arabic pairs...")
def cross_lingual():
    x = load_pairs("en-ar")
    sims = [sbert_sim(a, b) for a, b in zip(x.sentence1, x.sentence2)]
    return float(spearmanr(sims, x.score)[0])


@st.cache_resource(show_spinner="Indexing words...")
def word_matrix(lang):
    w2v, _ = load_vectors(lang)
    words = list(w2v)
    M = np.stack([w2v[w] for w in words])
    M /= np.linalg.norm(M, axis=1, keepdims=True) + 1e-9
    return words, M


def neighbours(word, lang, k):
    w2v, _ = load_vectors(lang)
    key = next((v for v in variants(word.strip().lower()) if v in w2v), None)
    if key is None:
        return None
    words, M = word_matrix(lang)
    s = M @ (w2v[key] / (np.linalg.norm(w2v[key]) + 1e-9))
    top = [i for i in np.argsort(-s)[:k + 1] if words[i] != key][:k]
    return pd.DataFrame({"word": [words[i] for i in top], "similarity": [float(s[i]) for i in top]})


# ---------- Pages ----------
def set_example(a, b):
    st.session_state.text1, st.session_state.text2 = a, b


def page_overview():
    st.markdown("""
    <div style="padding:2.2rem 2.4rem;border-radius:24px;background:linear-gradient(120deg,#087e78,#164865);color:#fff;margin:1rem 0 1.4rem">
      <div style="font-size:.78rem;letter-spacing:.13em;text-transform:uppercase;opacity:.82">Bilingual NLP · English + Arabic</div>
      <div style="font-size:2.15rem;font-weight:800;line-height:1.15;margin:.7rem 0">Do these sentences<br>mean the same thing?</div>
      <div style="font-size:1rem;max-width:660px;opacity:.9">Explore six approaches to sentence meaning, from word overlap to multilingual AI embeddings.</div>
    </div>
    """, unsafe_allow_html=True)
    st.markdown("### Your project workspace")
    cols = st.columns(4)
    tiles = [
        ("01", "Compare", "Score two English or Arabic sentences with six methods."),
        ("02", "Evaluate", "Measure model agreement with human ratings."),
        ("03", "Investigate", "Find the sentence pairs models rank incorrectly."),
        ("04", "Explore words", "Discover related words in pretrained vectors."),
    ]
    for col, (number, title, description) in zip(cols, tiles):
        with col:
            with st.container(border=True):
                st.caption(number)
                st.markdown(f"#### {title}")
                st.write(description)
    st.markdown("### Built by")
    with st.container(border=True):
        team_cols = st.columns(3)
        for i, name in enumerate(TEAM):
            team_cols[i % 3].markdown(f"**{name}**")
    st.caption("Choose a workspace from the left menu to get started. Use Appearance at the top of the menu to switch themes.")


def page_compare():
    st.header("Compare two texts")
    st.caption("Explore how six similarity methods judge the meaning of a sentence pair.")
    examples = [("car", "automobile"), ("سيارة", "عربة"), ("He is happy", "He is not happy")]
    st.markdown("**Try a sample pair**")
    for col, (a, b) in zip(st.columns(3), examples):
        col.button(f"{a}  ↔  {b}", on_click=set_example, args=(a, b), use_container_width=True)
    left, right = st.columns(2)
    a = left.text_area("Sentence A", key="text1", height=145,
                       placeholder="Type or paste a sentence…")
    b = right.text_area("Sentence B", key="text2", height=145,
                       placeholder="Type or paste a sentence…")
    if not st.button("✦  Compare sentences", type="primary", use_container_width=True):
        return
    if not a.strip() or not b.strip():
        st.warning("Enter both texts, then compare.")
        return
    ar = [bool(re.search(r"[\u0600-\u06FF]", s)) for s in (a, b)]
    if ar[0] != ar[1]:
        st.info("The texts are in different languages, so only Sentence-BERT can compare them.")
        scores = {"Sentence-BERT": sbert_sim(a, b)}
    else:
        scores = all_sims(a, b, "ar" if ar[0] else "en")
    best = max(scores, key=scores.get)
    st.success(f"Closest match by this set of methods: **{best}** ({scores[best]:.3f})")
    table = pd.DataFrame({"Method": list(scores), "Cosine similarity": list(scores.values())})
    st.dataframe(
        table, hide_index=True, use_container_width=True,
        column_config={"Cosine similarity": st.column_config.NumberColumn(format="%.3f")},
    )
    st.caption("Higher cosine similarity indicates more similar representations. Results are model estimates, not human judgments.")


def page_evaluation():
    st.header("Evaluation on SemEval-2017 STS")
    st.caption("Compare each method with human similarity ratings on 250 sentence pairs per language.")
    st.info("Pearson measures linear agreement; Spearman measures whether model and human rankings move together. Both range from −1 to 1.")
    if st.button("Run evaluation", type="primary"):
        st.session_state.run_eval = True
    if not st.session_state.get("run_eval"):
        return
    outputs = {l: evaluate(l) for l in LANGS}
    results = pd.concat([outputs[l][1] for l in LANGS], ignore_index=True)
    st.subheader("Method scorecard")
    st.dataframe(results.pivot(index="method", columns="language",
                               values=["Pearson", "Spearman"]).round(3),
                 use_container_width=True)
    st.download_button("Download results.csv", results.to_csv(index=False),
                       "results.csv", "text/csv")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    results.pivot(index="method", columns="language", values="Spearman").plot.barh(
        ax=ax, title="Spearman correlation")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    for l, name in LANGS.items():
        st.subheader(f"{name}: human score (x) vs model similarity (y)")
        preds = outputs[l][0]
        df = load_pairs(f"{l}-{l}")
        fig, axes = plt.subplots(2, 3, figsize=(12, 7), sharex=True)
        for ax, m in zip(axes.flat, preds):
            ax.scatter(df.score, preds[m], s=8, alpha=.5)
            ax.set_title(m)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
        st.caption(f"Word2Vec vocabulary coverage: {load_vectors(l)[1]:.1%}")


def page_errors():
    st.header("Error analysis")
    st.caption("Find sentence pairs that are hardest for a selected method to rank correctly.")
    st.write("Pairs where a method's ranking disagrees most with the human ranking. "
             "Read them and label the cause: negation, paraphrase, word order or missing words.")
    c1, c2, c3 = st.columns(3)
    lang = c1.selectbox("Language", list(LANGS), format_func=LANGS.get)
    method = c2.selectbox("Method", ["TF-IDF", "TF-IDF - stopwords", "TF-IDF + stemming",
                                     "Word2Vec mean", "Word2Vec TF-IDF weighted",
                                     "Sentence-BERT"], index=2)
    n = c3.slider("Number of pairs", 3, 20, 5)
    if st.button("Show worst pairs", type="primary"):
        st.session_state.show_errors = True
    if not st.session_state.get("show_errors"):
        return
    preds, _ = evaluate(lang)
    df = load_pairs(f"{lang}-{lang}").copy()
    df["model"] = preds[method].values
    df["gap"] = df.model.rank(pct=True) - df.score.rank(pct=True)
    idx = df.gap.abs().sort_values(ascending=False).index[:n]
    st.table(df.loc[idx, ["sentence1", "sentence2", "score", "model", "gap"]])


def page_cross():
    st.header("Cross-lingual: English vs Arabic")
    st.caption("Test whether a multilingual model can compare sentences written in different languages.")
    st.write("TF-IDF cannot match different alphabets and the two Word2Vec spaces are not "
             "aligned, so only Sentence-BERT is used.")
    if st.button("Run cross-lingual test", type="primary"):
        st.metric("en-ar Spearman correlation", f"{cross_lingual():.3f}")


def page_words():
    st.header("Nearest words")
    st.caption("Explore which words have the closest Wikipedia2Vec embeddings.")
    c1, c2, c3 = st.columns([1, 2, 1])
    lang = c1.selectbox("Language", list(LANGS), format_func=LANGS.get)
    word = c2.text_input("Word", placeholder="university or جامعة")
    k = c3.slider("Results", 3, 20, 8)
    if word.strip():
        table = neighbours(word, lang, k)
        if table is None:
            st.warning("This word is not in the vocabulary. Try another spelling or language.")
        else:
            st.dataframe(table, hide_index=True, use_container_width=True)


PAGES = {
    "⌂  Project overview": page_overview,
    "✦  Compare texts": page_compare,
    "▥  Evaluation": page_evaluation,
    "⌕  Error analysis": page_errors,
    "⇄  Cross-lingual": page_cross,
    "◉  Nearest words": page_words,
}

st.sidebar.markdown("## Similarity Lab")
choice = st.sidebar.radio("Explore", list(PAGES), label_visibility="visible")
st.sidebar.markdown("---")
st.sidebar.markdown("### About this project\nCompare English and Arabic sentence meaning with six methods, inspect model errors, and evaluate against human ratings.")
st.sidebar.markdown("**Languages**\n\n🇬🇧 English · 🇪🇬 العربية")
with st.sidebar.expander("Project team"):
    for member in TEAM:
        st.write(member)
st.sidebar.markdown("---")
st.sidebar.markdown(
    "**Learn more**\n"
    "- [TfidfVectorizer](https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html)\n"
    "- [Wikipedia2Vec](https://wikipedia2vec.github.io/wikipedia2vec/) ([paper](https://arxiv.org/abs/1812.06280))\n"
    "- [Sentence Transformers](https://sbert.net/) ([paper](https://arxiv.org/abs/1908.10084))\n"
    f"- [Model used](https://huggingface.co/{SBERT_NAME})"
)
PAGES[choice]()