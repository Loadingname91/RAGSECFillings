# Product Requirements Document: RAG-based SEC Filing Q&A (without Reranker)

## 1. Title & Overview

**Title:** RAG-based SEC Filing Question Answering System

**Summary:** A Python script that answers questions about a specific SEC filing (Tesla 10-K 2023) using Retrieval-Augmented Generation (RAG). The system fetches the filing from a public URL, chunks and indexes it with FAISS, and uses LangChain with Qwen3 embedding and LLM models (via Ollama) to answer user questions. All LangChain calls are observable in LangSmith.

---

## 2. Pseudo-Code Design

### Functions

| Function | Description |
|----------|-------------|
| **get_document** | Fetches the SEC filing HTML from the given URL using a web loader with configurable User-Agent (and optional Accept-Encoding) so all requests to sec.gov use compliant headers. Returns the loaded document. |
| **get_chunks** | Splits the document into text chunks of 500 characters with 50-character overlap. Returns a list of chunks. |
| **create_embedding_model** | Loads and returns the Qwen3-Embedding 0.6 B model via OllamaEmbeddings (no HuggingFace). |
| **build_index** | Builds a FAISS vector index from document chunks using the embedding model, processing chunks in configurable batches (e.g., 50) for stability and progress. Returns the index. |
| **generate_query_embedding** | Given a question string and the embedding model, produces the query embedding vector. |
| **retrieve_documents** | Uses the query embedding to retrieve the top-k (default 12) relevant chunks from the index. Returns the list of retrieved chunks. |
| **setup_qa_chain** | Builds a LangChain pipeline: question → query embedding → retrieve_documents → augmented prompt with retrieved chunks → Qwen3:0.6B LLM. Returns the chain. |
| **main** | Orchestrates: get_document → get_chunks → create_embedding_model → build_index → setup_qa_chain; then runs the chain with a sample question and prints the answer. |

### Inputs & Outputs

| Function | Inputs | Outputs |
|----------|--------|---------|
| **get_document** | `url: str`, `user_agent: str` (configurable), optional `accept_encoding: str` | `Document` (LangChain) |
| **get_chunks** | `document: Document`, `chunk_size: int = 500`, `chunk_overlap: int = 50` | `list[str]` (or list of LangChain `Document` chunks) |
| **create_embedding_model** | (none or optional model name string) | `OllamaEmbeddings` instance |
| **build_index** | `chunks: list`, `embedding_model: OllamaEmbeddings`, `batch_size: int = 50` | FAISS index (e.g., `FAISS` retriever or index object) |
| **generate_query_embedding** | `question: str`, `embedding_model: OllamaEmbeddings` | `list[float]` (embedding vector) |
| **retrieve_documents** | `query_embedding: list[float]`, index/retriever, `top_k: int = 12` | `list[Document]` (or list of chunks) |
| **setup_qa_chain** | FAISS retriever (or index + embedding model), LLM (Qwen3:0.6B via Ollama) | LangChain chain (e.g., `RetrievalQA` or equivalent) |
| **main** | (none; may use config/env for URL, User-Agent, batch size, top_k) | (none; prints answer) |

### LangChain Classes & LangSmith Tracing

- **get_document:** Use `WebBaseLoader` (or similar) with `header_template` / request options to pass `User-Agent` and optionally `Accept-Encoding` for sec.gov. Ensure the loader is used within a traced run so the HTTP request appears in LangSmith.
- **get_chunks:** Use `RecursiveCharacterTextSplitter` (or `CharacterTextSplitter`) from `langchain_text_splitters` with `chunk_size=500`, `chunk_overlap=50`. Wrap in `@traceable` or use within a LangSmith-instrumented chain so split operations are logged.
- **create_embedding_model:** Use `OllamaEmbeddings(model="qwen3-embedding:0.6b")` (or the exact Ollama model tag). No HuggingFace. Enable LangSmith by setting `LANGCHAIN_TRACING_V2=true` and `LANGCHAIN_API_KEY` so embedding calls are traced.
- **build_index:** Use `FAISS.from_documents(documents, embeddings)` (or equivalent) with batching: embed in batches of `batch_size` (e.g., 50), then add to FAISS. Use the same `OllamaEmbeddings` instance so each batch embed is visible in LangSmith.
- **generate_query_embedding:** Call `embedding_model.embed_query(question)`; this will be traced if LangSmith is enabled.
- **retrieve_documents:** Use a `FAISS.as_retriever(search_kwargs={"k": 12})` (or equivalent) so retrieval shows up as a LangChain retriever step in LangSmith.
- **setup_qa_chain:** Use `RetrievalQA.from_chain_type` (or `create_retrieval_chain` + `create_stuff_documents_chain`) with the FAISS retriever and an LLM bound to `ChatOllama(model="qwen3:0.6b")`. The full chain (retrieve + prompt + LLM) will appear as a single trace in LangSmith with child spans for retrieval and LLM.

Ensure `LANGCHAIN_TRACING_V2=true` and `LANGCHAIN_PROJECT` (optional) are set so all these classes report to LangSmith.

---

## 3. Functional Flow

1. **Initialization / configuration**  
   Set the SEC filing URL, User-Agent, chunk parameters (500 / 50), embedding batch size (e.g., 50), and top_k (12). Ensure LangSmith env vars are set for tracing.

2. **Document loading**  
   `main` calls **get_document** with the URL and headers. **get_document** uses the web loader (e.g., `WebBaseLoader`) with the configured User-Agent (and optional Accept-Encoding) and returns one **Document**.

3. **Chunking**  
   `main` passes the document to **get_chunks**, which uses the text splitter (500 chars, 50 overlap) and returns a list of chunks.

4. **Embedding model**  
   `main` calls **create_embedding_model** to get an **OllamaEmbeddings** instance (Qwen3-Embedding 0.6 B).

5. **Index building**  
   `main` calls **build_index** with the chunks, the embedding model, and the chosen batch size. **build_index** embeds chunks in batches (e.g., 50), adds them to FAISS, and returns the index (or a retriever built from it).

6. **QA chain setup**  
   `main` calls **setup_qa_chain** with the retriever (top_k=12) and the Qwen3:0.6B LLM. **setup_qa_chain** builds a chain that: **generate_query_embedding** (inside the retriever) → **retrieve_documents** → build augmented prompt → call LLM. It returns this chain.

7. **Query execution**  
   `main` invokes the chain with a sample question (e.g., “What was Tesla’s total revenue in 2023?”). The chain runs: embed query → retrieve top 12 chunks → build context + question → LLM answer.

8. **Output**  
   The chain’s response is printed. All steps (load, split, embed, index, retrieve, LLM) appear in LangSmith under one run.

---

## 4. Assumptions & Constraints

- **Data source:** Single SEC filing URL is used: `https://www.sec.gov/Archives/edgar/data/1318605/000162828024002390/tsla-20231231.htm`. No authentication; public access only.
- **SEC EDGAR:** A valid, configurable `User-Agent` (and optionally `Accept-Encoding`) must be passed on all requests to sec.gov (e.g., via the loader’s header/request options). No error handling required for this PRD.
- **Embedding model:** Only **OllamaEmbeddings** with **Qwen3-Embedding 0.6 B** (e.g., `qwen3-embedding:0.6b` in Ollama). No HuggingFace or HuggingFaceInferenceAPIEmbeddings.
- **LLM:** Only **Qwen3:0.6B** via Ollama (e.g., `ChatOllama(model="qwen3:0.6b")`). The specified model names/versions are assumed to exist; no version changes in this PRD.
- **Chunking:** 500 characters per chunk, 50-character overlap.
- **Retrieval:** Top 12 chunks by default (configurable).
- **Batching:** Chunks are embedded in configurable batches (e.g., 50) when building the index.
- **LangChain:** Use LangChain classes (e.g., `WebBaseLoader`, `RecursiveCharacterTextSplitter`, `OllamaEmbeddings`, `FAISS`, `RetrievalQA` or `create_retrieval_chain` + `create_stuff_documents_chain`, `ChatOllama`) wherever applicable.
- **LangSmith:** All calls to these LangChain classes are observable in LangSmith; assume `LANGCHAIN_TRACING_V2=true` and a valid `LANGCHAIN_API_KEY` (and optional `LANGCHAIN_PROJECT`).
- **Environment:** Ollama is running locally with the required embedding and LLM models pulled. Python environment has the dependencies from `requirements.txt` installed.

---

## 5. Deliverables

- **prd.md:** This document.
- **requirements.txt:** Python dependencies with versions (e.g., `langchain`, `langchain-community`, `faiss-cpu`, `ollama`-related packages, etc.) for the above implementation.
