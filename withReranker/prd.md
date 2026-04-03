# Product Requirements Document: ReAct-Based SEC Filing Q&A with RAG and Tools

## 1. Title & Overview

**Title:** ReAct-Based SEC Filing Question Answering with RAG, Reranker, and External Tools

**Summary:** A Python system that answers questions about Tesla’s SEC filing using RAG (with query decomposition and reranking), LangChain, and LangSmith. It extends to the ReAct framework: the agent can use a retriever tool (document context), a web search tool (SerpAPI), and a director search tool (LinkedIn via SerpAPI) to answer questions that need both document context and external information (e.g., directors, LinkedIn profiles, financial goals, upcoming events).

---

## 2. Pseudo-Code Design

### Functions

| Function | Description |
|----------|-------------|
| **get_document** | Fetches the SEC filing from the given URL using a web loader with configurable User-Agent (and optional Accept-Encoding) so all requests to sec.gov use compliant headers. Returns the loaded document. |
| **get_chunks** | Splits the document into text chunks of 500 characters with 50-character overlap. Returns a list of chunks. |
| **create_embedding_model** | Loads and returns the Qwen3-Embedding 0.6 B model via OllamaEmbeddings (no HuggingFace). |
| **build_index** | Builds a FAISS vector index from document chunks using the embedding model, processing chunks in configurable batches (e.g., 50). Returns the index. |
| **generate_query_embedding** | Given a question string and the embedding model, produces the query embedding vector. |
| **retrieve_documents** | Uses the query embedding to retrieve the top-k (e.g., 30) relevant chunks from the index. Returns the list of retrieved chunks. |
| **retriever_tool** | Takes a question, decomposes it into subqueries via LLM, runs **generate_query_embedding** and **retrieve_documents** per subquery to get up to 30 chunks, reranks to 12 chunks, builds an augmented prompt with context, and calls GPT4o mini to answer from context. Repeats for all subqueries and concatenates answers. Returns the answer from the document context. |
| **websearch_tool** | Uses SerpAPIWrapper to run a web search, then processes and formats raw results (title, snippet, link) for up to a specified number of results (e.g., 5). Returns a readable string. |
| **director_search_tool** | Reloads the document and takes the last 2000 characters. Uses GPT4o mini to extract director/executive names (e.g., “Director”, “Chief Executive Officer and Director”) from that text. Calls SerpAPI with `site:linkedin.com/in/` in the query, uses `search.results()` for full structured data, and extracts URLs from `organic_results`. Returns a list of director names in CSV format with LinkedIn profiles. |
| **setup_react_chain** | Ensures the document is chunked and indexed (calls **get_document**, **get_chunks**, **build_index**). Creates a ReAct agent with GPT4o mini and tools: retriever_tool, websearch_tool, director_search_tool. Uses the system prompt from `react-prompt.md` and a normalizing ReAct output parser for robust tool-name parsing. Wraps the agent with AgentExecutor. Returns the fully set up ReAct agent. |
| **main** | Orchestrates: **get_document** → **get_chunks** → **create_embedding_model** → **build_index** → **setup_react_chain**; then invokes the ReAct agent with a sample question (e.g., directors, LinkedIn handles, financial goals, next auto show) and prints the answer. |

### Inputs & Outputs

| Function | Inputs | Outputs |
|----------|--------|---------|
| **get_document** | `url: str`, `user_agent: str`, optional `accept_encoding: str` | `Document` |
| **get_chunks** | `document: Document`, `chunk_size: int = 500`, `chunk_overlap: int = 50` | `list` of chunks |
| **create_embedding_model** | (none or optional model name) | `OllamaEmbeddings` instance |
| **build_index** | `chunks: list`, `embedding_model`, `batch_size: int = 50` | FAISS index (or retriever) |
| **generate_query_embedding** | `question: str`, `embedding_model` | `list[float]` |
| **retrieve_documents** | `query_embedding`, index/retriever, `top_k: int = 30` | `list[Document]` |
| **retriever_tool** | `question: str` | `str` (answer from document context) |
| **websearch_tool** | `query: str`, `num_results: int = 5` | `str` (formatted search results) |
| **director_search_tool** | (none; uses document path or source) | `str` (director names in CSV with LinkedIn URLs) |
| **setup_react_chain** | Index/retriever, LLM (GPT4o mini), tools, path to `react-prompt.md`, normalizing output parser | ReAct agent (with AgentExecutor) |
| **main** | (none; uses config/env) | (none; prints final answer) |

### Tool Roles (for ReAct agent)

| Tool | Purpose |
|------|---------|
| **Retriever tool** | Answers questions about Tesla’s SEC filing: financials, revenue, expenses, business operations, company information. |
| **Web Search tool** | Searches the web for current or future-oriented information not in the filing (e.g., upcoming events, auto shows, recent news, 2025 information). |
| **Director Search tool** | Finds board of directors, LinkedIn profiles, and education/background from the filing. Returns director names, LinkedIn URLs, and profile details. Use only when the user asks about directors or board members. |

### LangSmith Tracing

- **retriever_tool:** Trace creation and execution of the retriever chain (decomposition, embedding, retrieval, rerank, LLM), including time and performance per component.
- **websearch_tool:** Trace SerpAPIWrapper execution and result parsing, plus output.
- **director_search_tool:** Trace the LLM call for name extraction and the SerpAPI call, plus output (director names and LinkedIn profiles).
- **setup_react_chain:** Trace creation and execution of the ReAct agent and AgentExecutor.
- **main:** Trace the full flow (time, errors, outputs at each stage).

---

## 3. Functional Flow

1. **Initialization**  
   Set SEC filing URL, User-Agent, chunk parameters (500 / 50), embedding batch size (e.g., 50), retrieval top_k (30), rerank to 12, and LangSmith env vars.

2. **Document and index**  
   **main** calls **get_document** with URL and headers, then **get_chunks** to produce chunks. It calls **create_embedding_model** and **build_index** so the FAISS index is ready.

3. **ReAct agent setup**  
   **main** calls **setup_react_chain**, which uses the existing index and creates three tools: **retriever_tool**, **websearch_tool**, **director_search_tool**. It initializes a ReAct agent with GPT4o mini and the prompt from `react-prompt.md`, then wraps it with AgentExecutor.

4. **Query execution**  
   **main** invokes the ReAct agent with a sample question (e.g., “Who are the directors of Tesla? What are their LinkedIn handles? What are the financial goals of Tesla this year? What is the next auto show that Tesla will participate in?”).

5. **Agent loop**  
   The agent alternates Thought → Action (tool choice) → Action Input → Observation. It may call **retriever_tool** for filing content, **websearch_tool** for current/event info, and **director_search_tool** when the question is about directors or board. **retriever_tool** internally uses query decomposition, **generate_query_embedding**, **retrieve_documents** (30 chunks), rerank (12 chunks), and GPT4o mini to produce answers from context. **director_search_tool** uses the last 2000 characters of the document, GPT4o mini for name extraction, and SerpAPI with `site:linkedin.com/in/` and `search.results()` to get LinkedIn URLs.

6. **Final answer**  
   The agent produces a Final Answer from the tool observations. **main** prints it. All steps are traced in LangSmith.

---

## 4. Assumptions & Constraints

- **Data source:** Single SEC filing URL (e.g., Tesla 10-K). Public access only; no authentication.
- **SEC EDGAR:** A valid, configurable `User-Agent` (and optionally `Accept-Encoding`) must be used on all requests to sec.gov. Any 3rd party API access constraints from the existing prd apply (e.g., rate limits, keys).
- **Embedding model:** **OllamaEmbeddings** with **Qwen3-Embedding 0.6 B** (e.g., `qwen3-embedding:0.6b`). No HuggingFace. Assume this version exists.
- **LLM (QA and ReAct):** **GPT4o mini** for query decomposition, retriever answers, director extraction, and the ReAct agent. Assume the specified model/version exists; no version changes in this PRD.
- **Chunking:** 500 characters per chunk, 50-character overlap.
- **Retrieval and rerank:** Retrieve up to 30 documents per (sub)query, then rerank to 12 chunks for the augmented prompt.
- **SerpAPI:** Used for **websearch_tool** and **director_search_tool**. For director search: use `search.results()` (not `search.run()`), include `site:linkedin.com/in/` in the query string, and extract URLs from the `organic_results` array. No regex for parsing.
- **Director search:** Director names are extracted from the last 2000 characters of the reloaded document, with attention to signature-style sections (e.g., “Director”, “Chief Executive Officer and Director”).
- **ReAct prompt:** System prompt for the research assistant is read from `react-prompt.md` in the same folder.
- **ReAct agent output format:** The LLM must output tool calls in strict format: on the "Action:" line only the exact tool name (retriever_tool, websearch_tool, director_search_tool) with no parentheses or arguments; on the "Action Input:" line the input for that tool (or empty for director_search_tool). The prompt in react-prompt.md includes explicit format rules and examples. The implementation uses a normalizing ReAct output parser (e.g. strips trailing `()` from the action, normalizes tool input "None" to empty) passed to create_react_agent so the agent tolerates minor LLM formatting mistakes.
- **LangChain:** Use LangChain (e.g., `WebBaseLoader`, `RecursiveCharacterTextSplitter`, `OllamaEmbeddings`, FAISS, SerpAPIWrapper, ReAct agent, AgentExecutor) as specified.
- **LangSmith:** All relevant steps (retriever chain, web search, director search, ReAct agent, main) are traced; assume `LANGCHAIN_TRACING_V2=true` and a valid `LANGCHAIN_API_KEY` (and optional `LANGCHAIN_PROJECT`).
- **Environment:** Ollama running with the embedding model; API keys (e.g., SerpAPI) and Python dependencies from `requirements.txt` available.

---

## 5. Deliverables

- **prd.md:** This document.
- **requirements.txt:** Python dependencies with versions (e.g., `langchain`, `langchain-community`, `faiss-cpu`, Ollama-related packages, SerpAPI/client, etc.) for the above implementation.
