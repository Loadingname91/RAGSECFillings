"""
SEC Filing RAG Question Answering System
Uses LangChain, FAISS, Ollama (Qwen3) for retrieval-augmented QA on Tesla 2023 10-K.
All LangChain calls are traced in LangSmith when LANGCHAIN_TRACING_V2=true.
"""

import logging
import os
from concurrent.futures import ThreadPoolExecutor

try:
    from tqdm import tqdm
except ImportError:
    tqdm = None

from langchain_community.document_loaders import WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStoreRetriever
from langchain_core.runnables import RunnablePassthrough
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# Tesla 2023 Form 10-K URL (SEC EDGAR)
SEC_FILING_URL = "https://www.sec.gov/Archives/edgar/data/1318605/000162828024002390/tsla-20231231.htm"

# SEC EDGAR requires User-Agent with contact; replace with your email for production
SEC_USER_AGENT = "RAGSECFILLING/1.0 (Learning project; hiteshbalegar@gmail.com)"

# Model names per PRD
EMBEDDING_MODEL = "qwen3-embedding:0.6b"
LLM_MODEL = "qwen3:0.6b"

# Index build: batch size for embedding; number of workers (1 = sequential)
INDEX_BATCH_SIZE = 50
INDEX_N_WORKERS = 2


def get_document() -> Document:
    """Retrieves the SEC filing from the provided URL using WebBaseLoader."""
    # SEC.gov requires User-Agent with contact + Accept-Encoding for full response
    header_template = {
        "User-Agent": SEC_USER_AGENT,
        "Accept-Encoding": "gzip, deflate",
    }
    loader = WebBaseLoader(
        SEC_FILING_URL,
        header_template=header_template,
        requests_kwargs={"timeout": (30, 180)},
    )
    documents = loader.load()
    if not documents:
        return None
    document = documents[0]
    if len(document.page_content) < 20_000:
        logging.warning(
            "Document seems short (%d chars); load may be incomplete, answer may be wrong.",
            len(document.page_content),
        )
    return document


def get_chunks(document: Document) -> list[Document]:
    """Splits the document into smaller text chunks (500 chars, 50 overlap)."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
        length_function=len,
    )
    return splitter.split_documents([document])


def create_embedding_model() -> OllamaEmbeddings:
    """Initializes Ollama embeddings (Qwen3-Embedding 0.6B)."""
    return OllamaEmbeddings(model=EMBEDDING_MODEL)


def build_index(
    chunks: list[Document],
    embedding_model: OllamaEmbeddings,
):
    """Creates a FAISS vector store from document chunks with progress and optional parallelism."""
    texts = [d.page_content for d in chunks]
    metadatas = [d.metadata for d in chunks]
    total = len(chunks)
    batches = [
        chunks[i : i + INDEX_BATCH_SIZE]
        for i in range(0, len(chunks), INDEX_BATCH_SIZE)
    ]
    batch_texts_list = [[d.page_content for d in batch] for batch in batches]

    if INDEX_N_WORKERS <= 1:
        all_texts: list[str] = []
        all_embeddings: list[list[float]] = []
        batch_iter = enumerate(batch_texts_list)
        if tqdm:
            batch_iter = tqdm(
                enumerate(batch_texts_list),
                total=len(batches),
                desc="Building FAISS index",
                unit="batch",
            )
        for _, batch_texts in batch_iter:
            batch_embeddings = embedding_model.embed_documents(batch_texts)
            all_texts.extend(batch_texts)
            all_embeddings.extend(batch_embeddings)
            if not tqdm:
                done = len(all_texts)
                pct = 100 * done // total if total else 0
                print(f"  Embedding chunks {done}/{total} ({pct}%)")
        pairs = list(zip(all_texts, all_embeddings))
        return FAISS.from_embeddings(pairs, embedding_model, metadatas=metadatas)

    # Parallel path
    def embed_batch(batch_texts: list[str]) -> list[list[float]]:
        return embedding_model.embed_documents(batch_texts)

    if not tqdm:
        print(f"  Embedding batches in parallel ({INDEX_N_WORKERS} workers)...")
    with ThreadPoolExecutor(max_workers=INDEX_N_WORKERS) as executor:
        if tqdm:
            results = list(
                tqdm(
                    executor.map(embed_batch, batch_texts_list),
                    total=len(batches),
                    desc="Building FAISS index",
                    unit="batch",
                )
            )
        else:
            results = list(executor.map(embed_batch, batch_texts_list))
    if not tqdm:
        print("  Done. Building index.")
    all_texts = [t for batch in batch_texts_list for t in batch]
    all_embeddings = [e for batch_emb in results for e in batch_emb]
    pairs = list(zip(all_texts, all_embeddings))
    return FAISS.from_embeddings(pairs, embedding_model, metadatas=metadatas)


def generate_query_embedding(query: str, embedding_model: OllamaEmbeddings) -> list[float]:
    """Generates an embedding vector for the user's question."""
    return embedding_model.embed_query(query)


def retrieve_documents(query_embedding: list[float], index: FAISS, k: int = 12) -> list[Document]:
    """Finds the top k most relevant document chunks for the query embedding."""
    return index.similarity_search_by_vector(query_embedding, k=k)


def setup_qa_chain(retriever: VectorStoreRetriever, llm: ChatOllama):
    """
    Configures the RAG pipeline: retrieve top 12 chunks, augment prompt, generate via Qwen3.
    Returns a LangChain runnable chain.
    """
    prompt = ChatPromptTemplate.from_messages([
        ("system", "Answer the question based only on the following context.\n\nContext:\n{context}"),
        ("human", "{question}"),
    ])

    def format_docs(docs):
        return "\n\n".join(d.page_content for d in docs)

    chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    return chain


def main() -> None:
    """Orchestrates loading, indexing, QA chain, and prints answer to a sample question."""
    print("Creating embedding model...")
    embedding_model = create_embedding_model()

    print("Loading SEC filing from URL...")
    document = get_document()
    if not document:
        print("No document loaded. Exiting.")
        return

    print("Splitting into chunks...")
    chunks = get_chunks(document)
    print(f"Created {len(chunks)} chunks.")

    print("Building FAISS index...")
    index = build_index(chunks, embedding_model)

    retriever = index.as_retriever(search_kwargs={"k": 12})
    llm = ChatOllama(model=LLM_MODEL)
    chain = setup_qa_chain(retriever, llm)

    sample_question = "What was Tesla's total revenue in 2023?"
    print(f"\nQuestion: {sample_question}\n")
    print("Answer:")
    answer = chain.invoke(sample_question)
    print(answer)


if __name__ == "__main__":
    main()
