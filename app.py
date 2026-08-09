"""
app.py
-------
ModelMind — Streamlit chat UI.

Ask questions about your own ML experiment history and get answers
grounded in the actual logged runs (experiments/*.txt), retrieved via
FAISS + HuggingFace embeddings and answered by Groq's Llama 3.3.

Run locally:
    streamlit run app.py

Deploy:
    Push to GitHub -> Streamlit Community Cloud -> add GROQ_API_KEY
    as a secret. No local files or databases required at runtime;
    the vector index is rebuilt in memory on each app startup.
"""

import os
import sys

import streamlit as st

sys.path.append(os.path.join(os.path.dirname(__file__), "src"))

from rag_pipeline import build_rag_chain, build_vectorstore  # noqa: E402

st.set_page_config(page_title="ModelMind — Explain My Model", page_icon="🧠", layout="centered")


def get_api_key():
    # Prefer Streamlit secrets (deployment); fall back to env var (local dev)
    if "GROQ_API_KEY" in st.secrets:
        return st.secrets["GROQ_API_KEY"]
    return os.environ.get("GROQ_API_KEY", "")


@st.cache_resource(show_spinner="Indexing experiment reports...")
def load_chain(api_key: str):
    vectorstore = build_vectorstore()
    chain, retriever = build_rag_chain(vectorstore, api_key)
    return chain, retriever


def main():
    st.title("🧠 ModelMind")
    st.caption(
        "RAG over your own ML experiment logs — ask *why* a model behaved the way it did, "
        "grounded only in your actual training runs, not generic ML advice."
    )

    api_key = get_api_key()
    if not api_key:
        st.warning(
            "No Groq API key found. Add `GROQ_API_KEY` to `.streamlit/secrets.toml` "
            "locally, or as a secret in Streamlit Community Cloud."
        )
        st.stop()

    if not os.path.isdir("experiments") or not os.listdir("experiments"):
        st.error(
            "No experiment reports found. Run `python data/generate_data.py` then "
            "`python src/train_models.py` before launching the app."
        )
        st.stop()

    chain, retriever = load_chain(api_key)

    with st.sidebar:
        st.subheader("About this project")
        st.markdown(
            "**ModelMind** turns an ML experiment log into a queryable knowledge base.\n\n"
            "Every run of `train_models.py` (different algorithm, features, or "
            "hyperparameters) is written as a structured report. This app retrieves the "
            "most relevant reports for your question and answers using only that context."
        )
        st.subheader("Try asking")
        st.markdown(
            "- Why did recall drop when I removed OverTime?\n"
            "- Which run had the best F1 score?\n"
            "- Compare Random Forest and XGBoost on this dataset.\n"
            "- What are the top features driving attrition in the baseline model?"
        )
        if st.button("Clear chat"):
            st.session_state.messages = []
            st.rerun()

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and msg.get("sources"):
                with st.expander("Sources retrieved for this answer"):
                    for s in msg["sources"]:
                        st.markdown(f"- `{s}`")

    question = st.chat_input("Ask about your experiments...")
    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("Retrieving relevant experiments and reasoning..."):
                answer = chain.invoke(question)
                docs = retriever.invoke(question)
                run_ids = sorted({d.metadata.get("run_id", "unknown") for d in docs})
            st.markdown(answer)
            with st.expander("Sources retrieved for this answer"):
                for r in run_ids:
                    st.markdown(f"- `{r}`")

        st.session_state.messages.append(
            {"role": "assistant", "content": answer, "sources": run_ids}
        )


if __name__ == "__main__":
    main()
