"""
ReAct-Based SEC Filing Q&A with RAG, Reranker, and External Tools.
Colab-ready: single file, no external prompt file. Inlines ReAct prompt.
Set LANGCHAIN_TRACING_V2=true for LangSmith tracing.

Colab: Upload this file, then in a cell:
  !pip install langchain langchain-community langchain-core langchain-text-splitters langchain-ollama langchain-openai langchain-classic faiss-cpu beautifulsoup4 google-search-results sentence-transformers
  !python rag_sec_filing_colab.py
Or paste sections into notebook cells. Set OPENAI_API_KEY, SERPAPI_API_KEY (and optionally SEC_FILING_URL, SEC_USER_AGENT) in Colab env/secrets.
"""

import logging
import os

from langchain_community.document_loaders import WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaEmbeddings
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate, PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI
from langchain_community.utilities import SerpAPIWrapper
from langchain_core.tools import tool
from langchain_core.agents import AgentAction, AgentFinish
from langchain_classic.agents import create_react_agent, AgentExecutor
from langchain_classic.agents.agent import RunnableAgent
from langchain_classic.agents.output_parsers import ReActSingleInputOutputParser
from langchain_community.cross_encoders import HuggingFaceCrossEncoder

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
SEC_FILING_URL = os.environ.get(
    "SEC_FILING_URL",
    "https://www.sec.gov/Archives/edgar/data/1318605/000162828024002390/tsla-20231231.htm",
)
SEC_USER_AGENT = os.environ.get(
    "SEC_USER_AGENT",
    "RAGSECFILLING/1.0 (Learning project; hiteshbalegar@gmail.com)",
)
SEC_ACCEPT_ENCODING = "gzip, deflate"

CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
INDEX_BATCH_SIZE = 50
RETRIEVE_TOP_K = 30
RERANK_TOP_K = 12
WEBSEARCH_NUM_RESULTS = 5
DIRECTOR_DOC_TAIL_CHARS = 2000

EMBEDDING_MODEL = "qwen3-embedding:0.6b"
LLM_MODEL = "gpt-4o-mini"
RERANKER_MODEL = "BAAI/bge-reranker-base"

# ReAct prompt inlined (no react-prompt.md dependency)
REACT_PROMPT_TEMPLATE = """Your task is to gather relevant information to build context for the question. Focus on collecting details related to the question.
Gather as much context as possible before formulating your answer.

You have access to the following tools:

{tools}

Use the following format:

Question: The input question you must answer

Thought: you should always think about what to do

Action: the action to take should be one of [{tool_names}]

Action Input: the input to the action

Observation: the result of the action

... (this Thought/Action/Action Input/Observation can repeat N times)

Thought: I now know the final answer

Final Answer: the final answer to the question.

Format rules:
- On the "Action:" line write ONLY one of these exact names: retriever_tool, websearch_tool, director_search_tool. Do not add parentheses or arguments.
- On the "Action Input:" line write the input (e.g. search query). For director_search_tool leave Action Input empty.

Example for a tool with input:
Action: retriever_tool
Action Input: Tesla revenue and financial goals

Example for a tool with no input:
Action: director_search_tool
Action Input:

Follow these steps:

Begin!

Question: {input}

Thought:{agent_scratchpad}
"""

logger = logging.getLogger(__name__)


class NormalizingReActParser(ReActSingleInputOutputParser):
    """ReAct parser that normalizes action names (e.g. director_search_tool() -> director_search_tool) and optional tool_input 'None' -> ''."""

    def parse(self, text: str) -> AgentAction | AgentFinish:
        result = super().parse(text)
        if isinstance(result, AgentFinish):
            return result
        action = result.tool.strip()
        if action.endswith("()"):
            action = action[:-2]
        tool_input = result.tool_input
        if isinstance(tool_input, str) and tool_input.strip() == "None":
            tool_input = ""
        return AgentAction(action, tool_input, result.log)


# ---------------------------------------------------------------------------
# Document & Chunking
# ---------------------------------------------------------------------------
def get_document(
    url: str | None = None,
    user_agent: str | None = None,
    accept_encoding: str | None = None,
) -> Document:
    """Fetches the SEC filing from the given URL with configurable User-Agent and optional Accept-Encoding."""
    url = url or SEC_FILING_URL
    user_agent = user_agent or SEC_USER_AGENT
    accept_encoding = accept_encoding or SEC_ACCEPT_ENCODING
    header_template = {
        "User-Agent": user_agent,
        "Accept-Encoding": accept_encoding,
    }
    loader = WebBaseLoader(
        url,
        header_template=header_template,
        requests_kwargs={"timeout": (30, 180)},
    )
    documents = loader.load()
    if not documents:
        raise ValueError("No document loaded from URL")
    doc = documents[0]
    if len(doc.page_content) < 20_000:
        logging.warning(
            "Document seems short (%d chars); load may be incomplete.",
            len(doc.page_content),
        )
    return doc


def get_chunks(
    document: Document,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> list[Document]:
    """Splits the document into text chunks of chunk_size characters with chunk_overlap overlap."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
    )
    return splitter.split_documents([document])


# ---------------------------------------------------------------------------
# Embedding & Index
# ---------------------------------------------------------------------------
def create_embedding_model() -> OllamaEmbeddings:
    """Loads and returns the Qwen3-Embedding 0.6 B model via OllamaEmbeddings."""
    return OllamaEmbeddings(model=EMBEDDING_MODEL)


def build_index(
    chunks: list[Document],
    embedding_model: OllamaEmbeddings,
    batch_size: int = INDEX_BATCH_SIZE,
) -> FAISS:
    """Builds a FAISS vector index from document chunks, processing in batches."""
    texts = [d.page_content for d in chunks]
    metadatas = [d.metadata for d in chunks]
    all_embeddings = []
    for i in range(0, len(chunks), batch_size):
        batch_texts = texts[i : i + batch_size]
        all_embeddings.extend(embedding_model.embed_documents(batch_texts))
    text_embedding_pairs = list(zip(texts, all_embeddings))
    return FAISS.from_embeddings(
        text_embedding_pairs,
        embedding_model,
        metadatas=metadatas,
    )


def generate_query_embedding(question: str, embedding_model: OllamaEmbeddings) -> list[float]:
    """Given a question and the embedding model, produces the query embedding vector."""
    return embedding_model.embed_query(question)


def retrieve_documents(
    query_embedding: list[float],
    index: FAISS,
    top_k: int = RETRIEVE_TOP_K,
) -> list[Document]:
    """Uses the query embedding to retrieve the top-k relevant chunks from the index."""
    return index.similarity_search_by_vector(query_embedding, k=top_k)


def _rerank_documents(
    query: str,
    documents: list[Document],
    reranker: HuggingFaceCrossEncoder,
    top_k: int = RERANK_TOP_K,
) -> list[Document]:
    """Reranks documents by relevance to the query using a cross-encoder; returns top_k."""
    if not documents or len(documents) <= top_k:
        return documents[:top_k]
    pairs = [(query, d.page_content) for d in documents]
    scores = list(reranker.score(pairs))
    indexed = list(zip(scores, documents))
    indexed.sort(key=lambda x: x[0], reverse=True)
    return [d for _, d in indexed[:top_k]]


# ---------------------------------------------------------------------------
# Retriever tool (query decomposition, retrieve 30, rerank 12, LLM answer)
# ---------------------------------------------------------------------------
def _create_retriever_tool(
    index: FAISS,
    embedding_model: OllamaEmbeddings,
    llm: ChatOpenAI,
    reranker: HuggingFaceCrossEncoder,
) -> object:
    """Builds the retriever tool that uses decomposition, retrieval, rerank, and LLM."""

    DECOMPOSE_PROMPT = """Given the following question, break it into 1 to 3 short sub-questions that would help answer it using a document. Output ONLY the sub-questions, one per line, no numbering or bullets."""
    QA_PROMPT = ChatPromptTemplate.from_messages([
        ("system", "Answer based only on the following context.\n\nContext:\n{context}"),
        ("human", "{question}"),
    ])

    def _decompose(question: str) -> list[str]:
        prompt = ChatPromptTemplate.from_messages([
            ("human", DECOMPOSE_PROMPT + "\n\nQuestion: {q}"),
        ])
        messages = prompt.format_messages(q=question)
        out = llm.invoke(messages)
        text = out.content if hasattr(out, "content") else str(out)
        lines = [s.strip() for s in text.strip().split("\n") if s.strip()]
        if not lines:
            return [question]
        return lines[:3]

    @tool
    def retriever_tool(question: str) -> str:
        """Answers questions about Tesla's SEC filing: financials, revenue, expenses, business operations, company information. Use this for filing-specific facts."""
        subqueries = _decompose(question)
        answers = []
        qa_chain = QA_PROMPT | llm | StrOutputParser()
        for sq in subqueries:
            q_emb = generate_query_embedding(sq, embedding_model)
            docs = retrieve_documents(q_emb, index, top_k=RETRIEVE_TOP_K)
            reranked = _rerank_documents(sq, docs, reranker, top_k=RERANK_TOP_K)
            context = "\n\n".join(d.page_content for d in reranked)
            resp = qa_chain.invoke({"context": context, "question": sq})
            answers.append(resp)
        return "\n\n".join(answers)

    return retriever_tool


# ---------------------------------------------------------------------------
# Web search tool
# ---------------------------------------------------------------------------
def _create_websearch_tool(num_results: int = WEBSEARCH_NUM_RESULTS) -> object:
    """Uses SerpAPIWrapper to run a web search and format title, snippet, link for up to num_results."""

    @tool
    def websearch_tool(query: str) -> str:
        """Searches the web for current or future-oriented information not in the filing (e.g., upcoming events, auto shows, recent news). Use for events, 2025 info, next auto show."""
        search = SerpAPIWrapper()
        raw = search.results(query)
        snippets = []
        for item in raw.get("organic_results", [])[:num_results]:
            title = item.get("title", "")
            snippet = item.get("snippet", "")
            link = item.get("link", "")
            snippets.append(f"Title: {title}\nSnippet: {snippet}\nLink: {link}")
        if not snippets:
            return "No search results found."
        return "\n\n---\n\n".join(snippets)

    return websearch_tool


# ---------------------------------------------------------------------------
# Director search tool
# ---------------------------------------------------------------------------
def _create_director_search_tool(llm: ChatOpenAI) -> object:
    """Reloads document, takes last 2000 chars, extracts director/exec names with LLM, then SerpAPI site:linkedin.com/in/ and returns CSV of names with LinkedIn URLs."""

    EXTRACT_PROMPT = """From the following text (often from signature blocks of an SEC filing), extract the full names of people who are directors or C-level executives (e.g. "Director", "Chief Executive Officer and Director"). Output only the full names, one per line, no titles."""

    @tool
    def director_search_tool() -> str:
        """Finds board of directors and their LinkedIn profiles from the SEC filing. Use only when the user asks about directors or board members."""
        doc = get_document()
        tail = doc.page_content[-DIRECTOR_DOC_TAIL_CHARS:]
        prompt = ChatPromptTemplate.from_messages([
            ("human", EXTRACT_PROMPT + "\n\nText:\n{text}"),
        ])
        messages = prompt.format_messages(text=tail)
        out = llm.invoke(messages)
        text = out.content if hasattr(out, "content") else str(out)
        names = [s.strip() for s in text.strip().split("\n") if s.strip()]
        if not names:
            return "No director/executive names extracted from the document."
        search = SerpAPIWrapper()
        rows = []
        for name in names[:15]:
            q = f"site:linkedin.com/in/ {name}"
            res = search.results(q)
            link = ""
            for org in res.get("organic_results", [])[:1]:
                link = org.get("link", "")
                break
            rows.append(f"{name},{link}" if link else name)
        return "Name,LinkedIn URL\n" + "\n".join(rows)

    return director_search_tool


# ---------------------------------------------------------------------------
# ReAct agent setup
# ---------------------------------------------------------------------------
def setup_react_chain(
    index: FAISS,
    embedding_model: OllamaEmbeddings,
    llm: ChatOpenAI,
    reranker: HuggingFaceCrossEncoder,
) -> AgentExecutor:
    """Creates ReAct agent with retriever_tool, websearch_tool, director_search_tool using inlined prompt; wraps with AgentExecutor."""
    prompt = PromptTemplate.from_template(REACT_PROMPT_TEMPLATE)
    retriever_tool = _create_retriever_tool(index, embedding_model, llm, reranker)
    websearch_tool = _create_websearch_tool()
    director_search_tool = _create_director_search_tool(llm)
    tools = [retriever_tool, websearch_tool, director_search_tool]

    agent_runnable = create_react_agent(
        llm, tools, prompt, output_parser=NormalizingReActParser()
    )
    agent = RunnableAgent(
        runnable=agent_runnable,
        input_keys_arg=["input"],
        return_keys_arg=["output"],
    )
    return AgentExecutor(
        agent=agent,
        tools=tools,
        verbose=True,
        max_iterations=10,
        handle_parsing_errors=True,
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    """Orchestrates: get_document -> get_chunks -> create_embedding_model -> build_index -> setup_react_chain; invokes ReAct agent with a sample question and prints the answer."""
    print("Loading SEC filing...")
    document = get_document()
    print("Splitting into chunks...")
    chunks = get_chunks(document)
    print(f"Created {len(chunks)} chunks.")
    print("Creating embedding model...")
    embedding_model = create_embedding_model()
    print("Building FAISS index...")
    index = build_index(chunks, embedding_model)
    print("Creating LLM (GPT4o mini) and reranker...")
    llm = ChatOpenAI(model=LLM_MODEL, temperature=0,api_key=os.environ.get("OPENAI_API_KEY"))
    reranker = HuggingFaceCrossEncoder(model_name=RERANKER_MODEL)
    print("Setting up ReAct chain...")
    agent_executor = setup_react_chain(index, embedding_model, llm, reranker)

    sample_question = (
        "Who are the directors of Tesla? What are their LinkedIn handles? "
        "What are the financial goals of Tesla this year? What is the next auto show that Tesla will participate in?"
    )
    print(f"\nQuestion: {sample_question}\n")
    result = agent_executor.invoke({"input": sample_question})
    print("\nFinal Answer:")
    print(result.get("output", result))


if __name__ == "__main__":
    main()
