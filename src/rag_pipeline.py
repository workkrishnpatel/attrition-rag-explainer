"""
rag_pipeline.py
-----------------
Builds the RAG layer on top of the experiment reports written by
src/train_models.py.

Pipeline:
    experiments/*.txt
        -> load as LangChain Documents
        -> split into chunks
        -> embed with a free local HuggingFace sentence-transformer
        -> index in an in-memory FAISS vector store
        -> wrap in a retriever + LCEL chain backed by Groq's Llama 3.3

Everything here is deployment-safe: the FAISS index is rebuilt in
memory on startup (cheap — it's a handful of short text files), so
there is no local database file the deployed app depends on.
"""

import glob
import os

from langchain_community.document_loaders import TextLoader
from langchain_community.vectorstores import FAISS
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

EXPERIMENTS_DIR = "experiments"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL = "llama-3.3-70b-versatile"

SYSTEM_PROMPT = """You are ModelMind, an assistant that explains a data scientist's own \
ML experiment history. You answer ONLY using the retrieved experiment reports given to \
you as context. Each report describes one training run: its configuration, metrics, top \
features, and notes.

Rules:
- Ground every claim in the retrieved context. If the context doesn't contain the answer, \
say so plainly instead of guessing.
- When comparing runs, cite the specific run_id (e.g. exp_01_logreg_baseline) and the exact \
metric values you're comparing.
- Be concise and precise, like a colleague reviewing experiment logs with you — not a \
generic ML tutor.
- If asked "why" something happened, reason from the metrics/feature-importance deltas \
actually present in the context, not from general ML theory alone.
"""

RAG_PROMPT = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_PROMPT),
    ("human", "Experiment reports (context):\n\n{context}\n\nQuestion: {question}"),
])


def load_experiment_documents(experiments_dir=EXPERIMENTS_DIR):
    """Load every experiment .txt report as a LangChain Document."""
    docs = []
    for path in sorted(glob.glob(os.path.join(experiments_dir, "*.txt"))):
        loader = TextLoader(path, encoding="utf-8")
        loaded = loader.load()
        for d in loaded:
            d.metadata["run_id"] = os.path.splitext(os.path.basename(path))[0]
        docs.extend(loaded)
    if not docs:
        raise FileNotFoundError(
            f"No experiment reports found in '{experiments_dir}/'. "
            f"Run `python src/train_models.py` first."
        )
    return docs


def build_vectorstore(experiments_dir=EXPERIMENTS_DIR):
    docs = load_experiment_documents(experiments_dir)

    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
    chunks = splitter.split_documents(docs)

    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    vectorstore = FAISS.from_documents(chunks, embeddings)
    return vectorstore


def format_docs(docs):
    return "\n\n---\n\n".join(
        f"[{d.metadata.get('run_id', 'unknown')}]\n{d.page_content}" for d in docs
    )


def build_rag_chain(vectorstore, groq_api_key, k=4):
    retriever = vectorstore.as_retriever(search_kwargs={"k": k})

    llm = ChatGroq(
        model=LLM_MODEL,
        temperature=0.1,
        api_key=groq_api_key,
    )

    chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | RAG_PROMPT
        | llm
        | StrOutputParser()
    )
    return chain, retriever


def ask(chain, retriever, question: str):
    """Convenience wrapper: returns (answer, source_documents)."""
    answer = chain.invoke(question)
    sources = retriever.invoke(question)
    return answer, sources


if __name__ == "__main__":
    # Quick manual smoke test (requires GROQ_API_KEY in env)
    import sys

    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        print("Set GROQ_API_KEY in your environment to run this smoke test.")
        sys.exit(1)

    vs = build_vectorstore()
    chain, retriever = build_rag_chain(vs, api_key)

    q = "Why did recall drop when the OverTime feature was removed?"
    ans, srcs = ask(chain, retriever, q)
    print("Q:", q)
    print("A:", ans)
    print("\nRetrieved from:", [s.metadata.get("run_id") for s in srcs])
