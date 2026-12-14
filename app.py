"""Sentence similarity in English and Arabic: TF-IDF vs Word2Vec vs Sentence-BERT.

Run with:  streamlit run app.py
"""
import re

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from data import load_pairs
from ensemble import ensemble_similarity, evaluate_baselines, evaluate_ensemble
from errors import worst_pairs
from preprocess import normalize_ar, prep, tokenize
from sbert_sim import ALL_METHODS, MODEL as SBERT_NAME, cross_lingual, sbert_sim
from w2v_sim import load_vectors, neighbours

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
def all_sims(s1, s2, lang):
    return {name: method(s1, s2, lang) for name, method in ALL_METHODS.items()}


@st.cache_data(show_spinner="Scoring all sentence pairs...")
def evaluate(lang):
    return evaluate_baselines(lang)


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
        ("01", "Compare", "Score sentences with six methods and a learned ensemble."),
        ("02", "Evaluate", "Measure each model's agreement with human ratings."),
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
    include_ensemble = st.checkbox(
        "Include the learned ensemble estimate",
        help="First use trains and selects a score-combining model on separate STS training data.",
    )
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
    if include_ensemble:
        if ar[0] != ar[1]:
            st.info("The learned ensemble is trained for same-language pairs; this mixed-language pair uses Sentence-BERT.")
        else:
            lang = "ar" if ar[0] else "en"
            with st.spinner("Training the ensemble on separate sentence-pair data…"):
                estimate = ensemble_similarity(a, b, lang)
            st.metric("Learned ensemble estimate", f"{estimate:.2f} / 5")
            st.caption("This is a predicted human similarity rating on a 0–5 scale, shown separately from cosine scores.")


def page_evaluation():
    st.header("Evaluation on SemEval-2017 STS")
    st.caption("Compare each method with human similarity ratings on 250 sentence pairs per language.")
    st.info("Pearson measures linear agreement; Spearman measures whether model and human rankings move together. Both range from −1 to 1.")
    st.caption("The first run also computes ensemble features for thousands of training pairs and may take several minutes; models are cached for the current app session.")
    if st.button("Run evaluation", type="primary"):
        st.session_state.run_eval = True
    if not st.session_state.get("run_eval"):
        return
    st.info("The ensemble is trained on a separate STS corpus. Mirrored pairs and exact matches to the SemEval test set are removed; model candidates are selected with five-fold cross-validation on training data.")
    outputs = {l: evaluate(l) for l in LANGS}
    results = pd.concat([outputs[l][1] for l in LANGS], ignore_index=True)
    selected = {}
    for lang, language_name in LANGS.items():
        with st.spinner(f"Training and evaluating the {language_name} ensemble…"):
            predictions, model_info = evaluate_ensemble(lang)
        preds = outputs[lang][0].copy()
        preds["Learned ensemble"] = predictions
        outputs[lang] = (preds, outputs[lang][1])
        selected[language_name] = model_info
        results = pd.concat([results, pd.DataFrame([{
            "language": lang,
            "method": "Learned ensemble",
            "Pearson": model_info["Pearson"],
            "Spearman": model_info["Spearman"],
        }])], ignore_index=True)
    st.subheader("Method scorecard")
    st.dataframe(results.pivot(index="method", columns="language",
                               values=["Pearson", "Spearman"]).round(3),
                 use_container_width=True)
    leaders = results.loc[results.groupby("language").Spearman.idxmax(),
                          ["language", "method", "Pearson", "Spearman"]]
    st.markdown("#### Best held-out method by language")
    st.dataframe(leaders, hide_index=True, use_container_width=True)
    st.caption("Ensemble selection: " + " · ".join(
        f"{language}: {info['Selected model']} (5-fold training Spearman {info['CV scores'][info['Selected model']]:.3f}, {info['Training pairs']:,} pairs)"
        for language, info in selected.items()
    ))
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
        fig, axes = plt.subplots(2, 4, figsize=(14, 7), sharex=True)
        for ax, m in zip(axes.flat, preds):
            ax.scatter(df.score, preds[m], s=8, alpha=.5)
            ax.set_title(m)
        for ax in axes.flat[len(preds):]:
            ax.set_visible(False)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
        st.caption(f"Word2Vec vocabulary coverage: {load_vectors(l)[1]:.1%}")


def page_preprocessing():
    st.subheader("Preprocessing output")
    st.caption("Enter a sentence to inspect the tokens produced at each preprocessing step.")
    lang = st.selectbox("Text language", list(LANGS), format_func=LANGS.get,
                        key="preprocess_language")
    samples = {
        "en": "The children are not playing in the garden.",
        "ar": "الأطفال لا يلعبون في الحديقة.",
    }
    text = st.text_area("Text to preprocess", value=samples[lang],
                        key=f"preprocess_text_{lang}", height=110)
    if not text.strip():
        st.info("Enter some text to see the preprocessing output.")
        return

    raw_tokens = tokenize(text, lang)
    normalized = [normalize_ar(token) for token in raw_tokens] if lang == "ar" else raw_tokens
    clean_tokens = prep(text, lang, "clean")
    stemmed_tokens = prep(text, lang, "stem")
    count_cols = st.columns(3)
    count_cols[0].metric("Input tokens", len(raw_tokens))
    count_cols[1].metric("After stopword removal", len(clean_tokens))
    count_cols[2].metric("After stemming", len(stemmed_tokens))
    rows = [
        {"Stage": "Tokenization", "Output": " · ".join(raw_tokens)},
        {"Stage": "Arabic normalization" if lang == "ar" else "Normalized tokens",
         "Output": " · ".join(normalized)},
        {"Stage": "Stopword removal", "Output": " · ".join(clean_tokens)},
        {"Stage": "Stemming", "Output": " · ".join(stemmed_tokens)},
    ]
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    st.caption("Negation words such as “not” and “لا” are kept during stopword removal because they can reverse a sentence’s meaning.")


def page_preprocessing_evaluation():
    st.header("Preprocessing & evaluation")
    st.caption("Inspect text transformations and review how the models perform against human ratings.")
    preprocessing_tab, evaluation_tab = st.tabs(["Preprocessing output", "Evaluation output"])
    with preprocessing_tab:
        page_preprocessing()
    with evaluation_tab:
        page_evaluation()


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
    st.dataframe(worst_pairs(lang, method, n), hide_index=True, use_container_width=True)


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
    "⚙  Preprocessing & evaluation": page_preprocessing_evaluation,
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
