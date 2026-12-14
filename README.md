# Bilingual Sentence Similarity Lab

An interactive NLP project for comparing sentence meaning in **English and Arabic**. Explore classic text-matching methods alongside multilingual sentence embeddings, inspect model errors, and evaluate model scores against human judgments.

## Project at a glance

- **Languages:** English and Arabic, with English–Arabic comparison through Sentence-BERT
- **Application:** Streamlit web app
- **Benchmark:** SemEval-2017 STS cross-lingual dataset, loaded from Hugging Face Datasets
- **Methods:** TF-IDF, Word2Vec, and multilingual Sentence-BERT
- **Learned ensemble:** a per-language score-combining regressor, selected from four candidates using five-fold cross-validation
- **Interface:** Project overview, example comparisons, light and dark themes, and analysis tools

## Features

| Workspace | What you can do |
| --- | --- |
| **Project overview** | Get oriented, browse the project features, and see the team credits. |
| **Compare texts** | Compare a sentence pair with six methods. English–Arabic pairs use the multilingual Sentence-BERT model. |
| **Preprocessing & evaluation** | Inspect tokenization, Arabic normalization, stopword removal, and stemming outputs; view the benchmark evaluation in the same workspace. |
| **Evaluation** | Compare model scores with human ratings using Pearson and Spearman correlations. Explore charts and download the results as CSV. |
| **Learned ensemble** | During evaluation, train a score combiner on separate English/Arabic STS training pairs and compare it with the six base methods on the held-out SemEval test pairs. |
| **Error analysis** | Review sentence pairs where a selected model’s ranking differs most from the human ranking. |
| **Cross-lingual** | Evaluate Sentence-BERT on English–Arabic benchmark pairs. |
| **Nearest words** | Explore neighboring English or Arabic words in Wikipedia2Vec embeddings. |

Use the **Dark mode** switch in the sidebar to change the app’s appearance.

## Methods

- **TF-IDF:** cosine similarity over weighted token counts.
- **TF-IDF – stopwords:** TF-IDF after stopword removal. Negation terms are retained because they can change sentence meaning.
- **TF-IDF + stemming:** TF-IDF after stopword removal and English or Arabic stemming.
- **Word2Vec mean:** averages the available pretrained word vectors for each sentence.
- **Word2Vec TF-IDF weighted:** averages word vectors using TF-IDF weights.
- **Sentence-BERT:** compares multilingual transformer sentence embeddings.
- **Learned ensemble:** learns from the six method scores. Ridge regression, random forest, extra trees, and gradient boosting are compared with five-fold cross-validation; the selected model is then evaluated on the untouched SemEval test split.

## Run locally

### 1. Clone the repository

```bash
git clone https://github.com/michaelakram10/DataMining.git
cd DataMining
```

### 2. Install dependencies

It is recommended to use a virtual environment.

```bash
python -m venv .venv
```

Activate it, then install the packages:

```bash
# Windows PowerShell
.venv\Scripts\Activate.ps1

# macOS / Linux
source .venv/bin/activate

# Install project dependencies
python -m pip install -r requirements.txt
```

### 3. Start the app

```bash
streamlit run app.py
```

Streamlit will print a local URL to open in your browser. The first run may take longer while the app downloads the benchmark and training datasets, NLTK stopwords, pretrained Word2Vec vectors, and Sentence-BERT model. Training the learned ensemble scores thousands of sentence pairs and may take several minutes. Internet access is needed for these resources.

## Project files

```text
.
├── app.py              # Streamlit application
├── data.py             # Benchmark dataset loader
├── preprocess.py       # English and Arabic text normalization
├── tfidf_sim.py        # TF-IDF similarity functions
├── w2v_sim.py          # Word2Vec sentence embeddings and similarity
├── sbert_sim.py        # Sentence-BERT similarity and cross-lingual evaluation
├── evaluate.py         # Benchmark evaluation and score plots
├── ensemble.py         # Cross-validated score-combining regressors
├── errors.py           # Error-analysis helpers
├── requirements.txt    # Python dependencies
├── Project_Report.docx # Project report and complete application/module source listings
└── README.md           # Project overview and setup guide
```

The similarity and evaluation modules can also be run directly for small command-line demonstrations. The Streamlit interface is started with `streamlit run app.py`.

## Project team

- Michael Akram Naeem
- Yasser Yasser Mahmoud
- Mahgoub hany Mahgoub
- Yousef Basem Eldesouky
- Mohamed Mohamed Fawzy

## Report

See [Project_Report.docx](Project_Report.docx) for the project objectives, feature descriptions, method explanations, source-code walkthrough, run instructions, and complete listings for `app.py` and the supporting modules.

## Notes on results

Similarity scores are model estimates. Pearson and Spearman correlations summarize agreement with human ratings across benchmark examples; they do not guarantee that a model understands every individual sentence. Word2Vec results depend on how many input words are present in its vocabulary.

The current held-out run used 250 SemEval-2017 STS pairs per language. The learned ensemble was selected from Ridge, Random Forest, Extra Trees, and Gradient Boosting with five-fold cross-validation on separate training pairs. English selected Ridge regression (Spearman **0.889**, Pearson **0.892**) and improved over the strongest individual method, Sentence-BERT (Spearman **0.869**). Arabic selected Gradient Boosting (Spearman **0.778**, Pearson **0.777**); Sentence-BERT remained the Arabic leader (Spearman **0.792**, Pearson **0.789**). The English-Arabic Sentence-BERT score was Spearman **0.812**. See [Project_Report.docx](Project_Report.docx) for the full method-by-method comparison and evaluation details.

## References

- [Scikit-learn TF-IDF Vectorizer](https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html)
- [Wikipedia2Vec](https://wikipedia2vec.github.io/wikipedia2vec/) · [Paper](https://arxiv.org/abs/1812.06280)
- [Sentence Transformers](https://sbert.net/) · [Paper](https://arxiv.org/abs/1908.10084)
- [Multilingual MiniLM model](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2)
- [SemEval-2017 STS dataset](https://huggingface.co/datasets/mteb/sts17-crosslingual-sts)
- [Bilingual STS training pairs](https://huggingface.co/datasets/silma-ai/silma-arabic-english-sts-dataset-v1.0)
