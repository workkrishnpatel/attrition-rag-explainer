# 🧠 ModelMind — RAG-Powered ML Experiment Explainer

**Ask *why* your model behaved the way it did — and get an answer grounded in your
actual training runs, not generic ML advice.**

ModelMind turns an ML experimentation log into a queryable knowledge base. Every time
a model is trained with a different algorithm, feature set, or hyperparameter
configuration, the run is written as a structured "experiment report." Those reports
are embedded and indexed, and a RAG chat interface lets you ask natural-language
questions about your own experiment history — with every answer traceable back to the
specific runs it was retrieved from.

> Why did recall drop when I removed the OverTime feature?
> Which run had the best F1 score on the minority class?
> Compare Random Forest and XGBoost on this dataset.

Instead of digging through logs or notebooks to answer these, you just ask.

---

## Why this project exists

Most "RAG over PDFs" projects apply the same pattern to the same kind of document.
ModelMind applies RAG to something most portfolios never touch: **your own ML
experimentation process.** It sits at the intersection of classic data science
(training, evaluating, comparing models) and modern GenAI tooling (embeddings,
vector search, LLM-grounded Q&A) — two skills almost never demonstrated together in
one coherent project.

## Architecture

```
┌─────────────────────┐
│  data/generate_data  │  Seeded synthetic HR attrition dataset
│  .py                 │  (reproducible, no external download/auth needed)
└──────────┬───────────┘
           │
           ▼
┌──────────────────────┐
│  src/train_models.py  │  Trains 6 experiment variants:
│                       │  LogisticRegression, RandomForest, XGBoost
│                       │  (baseline + feature/hyperparameter changes)
└──────────┬───────────┘
           │  writes
           ▼
┌──────────────────────┐
│  experiments/*.txt    │  One structured report per run:
│                       │  config, metrics, confusion matrix,
│                       │  top features, interpretation notes
└──────────┬───────────┘
           │  loaded + chunked
           ▼
┌──────────────────────┐
│  src/rag_pipeline.py  │  HuggingFace embeddings (free, local)
│                       │  → FAISS vector store (in-memory)
│                       │  → retriever + LCEL chain
│                       │  → Groq Llama 3.3 70B (free API)
└──────────┬───────────┘
           │
           ▼
┌──────────────────────┐
│  app.py (Streamlit)   │  Chat interface. Every answer shows which
│                       │  experiment run(s) it was grounded in.
└──────────────────────┘
```

**No local database file, no persistent index on disk.** The FAISS index is rebuilt
in memory at app startup from the (small, text-only) experiment reports — this keeps
the app fully stateless and safe to deploy on Streamlit Community Cloud with zero
local-file dependencies.

## Tech stack

| Layer | Choice | Why |
|---|---|---|
| Modeling | scikit-learn, XGBoost | Standard, well-understood, resume-recognizable |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` | Free, runs locally, no API key needed |
| Vector store | FAISS (in-memory) | Fast, no external service, deployment-safe |
| LLM | Groq — Llama 3.3 70B | Free tier, fast inference, no credit card required |
| Orchestration | LangChain (LCEL) | Retriever → prompt → LLM → parser chain |
| UI | Streamlit | Fast to build, free hosting on Community Cloud |

## Project structure

```
modelmind/
├── app.py                     # Streamlit chat UI
├── requirements.txt
├── .env.example                # Template for local dev
├── .streamlit/
│   └── secrets.toml.example    # Template for Streamlit secrets
├── data/
│   ├── generate_data.py        # Synthetic dataset generator (seeded)
│   └── hr_attrition.csv        # Generated dataset (1,500 rows)
├── src/
│   ├── train_models.py         # Trains models, writes experiment reports
│   └── rag_pipeline.py         # Builds vectorstore + RAG chain
└── experiments/                # Generated: one .txt report per training run
    ├── exp_01_logreg_baseline.txt
    ├── exp_02_logreg_no_overtime.txt
    ├── exp_03_random_forest_default.txt
    ├── exp_04_random_forest_shallow.txt
    ├── exp_05_xgboost_default.txt
    ├── exp_06_xgboost_tuned.txt
    └── summary.json
```

## Running it locally

```bash
git clone https://github.com/workkrishnpatel/modelmind.git
cd modelmind
python -m venv venv && source venv/bin/activate   # optional but recommended
pip install -r requirements.txt

# 1. Generate the dataset
python data/generate_data.py

# 2. Train the experiment variants (writes experiments/*.txt)
python src/train_models.py

# 3. Add your free Groq API key
cp .streamlit/secrets.toml.example .streamlit/secrets.toml
# then edit .streamlit/secrets.toml and paste your key

# 4. Launch the app
streamlit run app.py
```

Get a free Groq API key at **[console.groq.com/keys](https://console.groq.com/keys)**
— no credit card required.

## Deploying (Streamlit Community Cloud — free)

1. Push this repo to GitHub.
2. Go to [share.streamlit.io](https://share.streamlit.io), connect your GitHub, and
   pick this repo + `app.py` as the entry point.
3. In the app's **Settings → Secrets**, add:
   ```toml
   GROQ_API_KEY = "your-key-here"
   ```
4. Deploy. Since `data/hr_attrition.csv` and `experiments/*.txt` are committed to the
   repo, the app works immediately — no training step needed at deploy time.

## Example interaction

**Q: Why did recall drop when I removed the OverTime feature?**
> In `exp_01_logreg_baseline` (full feature set), recall was 0.20. In
> `exp_02_logreg_no_overtime` (OverTime excluded), recall dropped to 0.13. OverTime
> was one of the strongest signals for the "will leave" class — without it, the model
> loses its clearest indicator and misses more employees who actually left.

**Q: Which run had the best F1 score?**
> `exp_01_logreg_baseline` had the highest F1 (0.31) among the logged runs, ahead of
> the XGBoost variants (`exp_05`: 0.28, `exp_06`: 0.21) and Random Forest variants
> (`exp_03`: 0.11, `exp_04`: 0.06) on this dataset.

*(Actual numbers depend on your local training run; the seeded dataset generator
keeps them reproducible run-to-run.)*

## Extending this project

- Log real experiments from an actual project you're working on instead of the
  synthetic dataset.
- Swap in `MLflow` for experiment tracking and auto-generate reports from its logs.
- Add a second retriever over model documentation (sklearn/XGBoost docs) so the bot
  can also explain *why* a technique behaves a certain way, not just what happened.
- Show retrieved chunk excerpts (not just run IDs) in the UI for full transparency.

## License

MIT — free to use, modify, and build on.
