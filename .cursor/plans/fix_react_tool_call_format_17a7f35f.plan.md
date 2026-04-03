---
name: Fix ReAct tool call format
overview: The agent fails because the LLM outputs tool calls in a function-call style (e.g. "director_search_tool()" or "retriever_tool(\"query\")") while the framework expects only the bare tool name on the Action line and the input on the Action Input line. Fix by clarifying the prompt and optionally adding a parser that normalizes the action name.
todos: []
isProject: false
---

# Fix ReAct agent "is not a valid tool" errors

## Root cause

The executor uses [langchain_classic ReActSingleInputOutputParser](.venv/lib/python3.10/site-packages/langchain_classic/agents/output_parsers/react_single_input.py). It parses:

- **Action:** regex captures everything after `Action:` until `Action Input:` as the **tool name**.
- **Action Input:** as the tool input.

The LLM is outputting:

- `Action: director_search_tool()` → parsed tool name is `"director_search_tool()"`.
- `Action: retriever_tool("Tesla directors...")` → parsed tool name is the full string.

Tool lookup uses exact match on `agent_action.tool` against `name_to_tool_map` (e.g. `"director_search_tool"`). So `"director_search_tool()"` does not match and triggers [InvalidTool](.venv/lib/python3.10/site-packages/langchain_classic/agents/tools.py) ("X is not a valid tool...").

Expected format (from the parser’s docstring) is:

- `Action: director_search_tool` (tool name only)
- `Action Input: ` (empty for no-arg tools)

---

## Approach

Two complementary changes in [withReranker/rag_sec_filing_colab.py](withReranker/rag_sec_filing_colab.py):

1. **Prompt update (primary)** – Make the ReAct format explicit so the model outputs the correct pattern.
2. **Custom output parser (optional, robust)** – Normalize the parsed action so minor mistakes (e.g. trailing `()`) still resolve to a valid tool.

---

## 1. Update the ReAct prompt

In [rag_sec_filing_colab.py](withReranker/rag_sec_filing_colab.py), tighten `REACT_PROMPT_TEMPLATE` (lines 54–87) so that:

- The **Action** line must contain **only** one of the listed tool names, with **no parentheses and no arguments** (e.g. `director_search_tool`, not `director_search_tool()`).
- The **Action Input** line must contain the input for that tool. For `director_search_tool` (no arguments), leave Action Input empty. For `retriever_tool` and `websearch_tool`, put the query string there.

Add a short “Format rules” block and one or two concrete examples, for example:

```text
Format rules:
- On the "Action:" line write ONLY one of these exact names: retriever_tool, websearch_tool, director_search_tool. Do not add parentheses or arguments.
- On the "Action Input:" line write the input (e.g. search query). For director_search_tool leave Action Input empty.

Example for a tool with input:
Action: retriever_tool
Action Input: Tesla revenue and financial goals

Example for a tool with no input:
Action: director_search_tool
Action Input:
```

Keep the rest of the template (Question, Thought, Observation, Final Answer) unchanged.

---

## 2. Optional: custom output parser to normalize action names

To tolerate outputs like `director_search_tool()` or stray spaces:

- Add a small helper that wraps the default ReAct parser’s behavior (or subclasses `ReActSingleInputOutputParser`).
- After parsing, normalize `action` before creating `AgentAction`:
  - Strip trailing `()` from the action string so `director_search_tool()` → `director_search_tool`.
  - Optionally: if `action` ends with `)`, remove a trailing `()` only (do not remove content that looks like arguments inside parentheses, to avoid mis-parsing `retriever_tool("query")`; rely on the prompt to put the query in Action Input).
- Optionally: if the tool is known to take no arguments (e.g. `director_search_tool`) and `tool_input` is the string `"None"`, set `tool_input` to `""` before creating `AgentAction`.
- Pass this custom parser into `create_react_agent(..., output_parser=your_parser)` in `setup_react_chain` (around line 321).

Implementation detail: use `create_react_agent`’s `output_parser` parameter (see [react/agent.py](.venv/lib/python3.10/site-packages/langchain_classic/agents/react/agent.py) line 20 and 139). Subclass or wrap `ReActSingleInputOutputParser`, override `parse()`, call `super().parse(text)` (or duplicate its regex logic), then normalize `action` (and if desired `tool_input`) and return `AgentAction(normalized_action, tool_input, text)` or `AgentFinish(...)` unchanged.

---

## 3. Apply to the non-Colab script (optional)

If you use [rag_sec_filing.py](withReranker/rag_sec_filing.py) with the same ReAct setup, apply the same prompt and parser changes there so behavior is consistent.

---

## 4. Related behavioural fixes

When implementing or documenting, ensure these related fixes are also in place (or reference them so implementers have one place to look):

- **Document load (RAG empty context):** Ensure full SEC document fetch: `WebBaseLoader(..., requests_kwargs={"timeout": (30, 180)})`. Optionally log a warning if `len(document.page_content) < 20_000`. (See [fix_rag_empty_context_de17f1d5.plan.md](.cursor/plans/fix_rag_empty_context_de17f1d5.plan.md).)
- **SEC short document (User-Agent):** Use a SEC-compliant User-Agent (name + contact, e.g. email) and `Accept-Encoding: gzip, deflate` in request headers so SEC returns the full 10-K. (See [fix_sec_short_document_load_1a9c2b0e.plan.md](.cursor/plans/fix_sec_short_document_load_1a9c2b0e.plan.md).)
- **Runtime dependencies:** SerpAPI tools (websearch_tool, director_search_tool) require the `google-search-results` package (`pip install google-search-results`). In Colab, ensure this is installed before running the agent. Optional: document known Colab quirk for sentence-transformers/accelerate (upgrade/restart if circular import).

---

## Summary

| Item | Location | Change |

|------|----------|--------|

| Prompt | `REACT_PROMPT_TEMPLATE` in `rag_sec_filing_colab.py` | Add explicit format rules and 2 examples (Action = tool name only; Action Input = query or empty). |

| Parser (optional) | New helper + `setup_react_chain` in `rag_sec_filing_colab.py` | Custom parser that strips trailing `()` from action and passes it to `create_react_agent`. |

| Consistency | `rag_sec_filing.py` | Same prompt/parser if that script uses the same agent. |

Prompt update alone is often enough; the custom parser makes the agent robust to small LLM formatting mistakes.