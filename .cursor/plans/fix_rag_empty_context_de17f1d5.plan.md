---
name: Fix RAG empty context
overview: The RAG script returns "no information" because the loaded SEC document is too small (~10 chunks). The 10-K file is ~2.67 MB; the loader likely gets a truncated response. Fix by ensuring the full page is fetched (timeout, optional size check) so enough chunks contain revenue data.
todos: []
isProject: false
---

# Fix RAG Returning "No Information" for Tesla Revenue

## Problem

The script runs but answers: *"The provided context does not mention Tesla's revenue or any financial figures for 2023."*

- Only **10 chunks** are created (~500 chars each → ~5k characters total).
- The Tesla 10-K at the given URL is **~2.67 MB** of HTML.
- So the loaded document is a tiny fraction of the real filing; revenue (and most financials) never make it into the index. With only 10 chunks, the retriever returns all of them and the LLM correctly says the context has no revenue.

## Root cause

[get_document](rag_sec_filing.py) uses `WebBaseLoader` with no `requests_kwargs`. If the default request timeout is short or the connection is slow, the response can be cut off before the full HTML is received, so `soup.get_text()` only sees the first part of the page (e.g. cover/TOC), not the financial sections.

## Approach

1. **Ensure full document fetch**  
In [rag_sec_filing.py](rag_sec_filing.py), pass `requests_kwargs` into `WebBaseLoader` with a **generous read timeout** so the full ~2.7 MB file can download (e.g. `timeout=(30, 180)` for 30s connect, 180s read). This follows [WebBaseLoader’s supported options](https://python.langchain.com/docs/integrations/document_loaders/web_base/) (`requests_kwargs`).

2. **Optional sanity check**  
After loading, if the document’s `page_content` length is below a threshold (e.g. 20,000 characters), log a warning that the load may be incomplete. No change to control flow; this is for debugging and user awareness.

## Implementation

**File: [rag_sec_filing.py](rag_sec_filing.py)**

- In `get_document()`:
- Instantiate `WebBaseLoader` with the existing `SEC_FILING_URL` and `header_template`.
- Add `requests_kwargs={"timeout": (30, 180)}` (or equivalent: 30s connect, 180s read) so the full SEC response can be received.
- Optionally after building the single document: if `len(document.page_content) < 20_000`, log a warning (e.g. `logging.warning` or `print`) that the document seems short and the answer may be incomplete.

**Constraints**

- Keep using the same SEC URL and LangChain’s `WebBaseLoader`; no new dependencies.
- No change to chunking (500/50), retrieval (k=12), or the QA chain.

## Expected outcome

- Full 10-K HTML is loaded, yielding hundreds (or thousands) of chunks.
- Retrieval can return chunks that contain revenue; the LLM can answer “What was Tesla’s total revenue in 2023?” from context (e.g. ~$96.8B or similar from the filing).