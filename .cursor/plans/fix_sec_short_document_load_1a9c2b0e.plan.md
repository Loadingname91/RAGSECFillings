---
name: Fix SEC short document load
overview: The document stays short (~3007 chars) because SEC EDGAR requires a User-Agent that declares the bot with contact info. Using only "RAGSECFILLING/1.0 (Learning project; Python)" can cause SEC to return a limited or notice page instead of the full 10-K. Fix by using a SEC-compliant User-Agent and optional headers.
todos: []
isProject: false
---

# Fix Short Document Load (3007 chars) — Root Cause and Fix

## Root cause

**SEC EDGAR’s “Fair access” policy** ([sec.gov/os/accessing-edgar-data](https://www.sec.gov/os/accessing-edgar-data)) says:

> Please declare your **user agent** in request headers.

> Sample: `User-Agent: Sample Company Name AdminContact@<sample company domain>.com`

When the User-Agent does **not** follow this (company/name + contact), SEC may treat the request as non‑compliant and respond with a **short page** (e.g. a notice or rate-limit page) instead of the full filing. The script uses:

```text
User-Agent: RAGSECFILLING/1.0 (Learning project; Python)
```

This has no email/contact, so SEC can respond with a ~3k character page instead of the full ~2.67 MB 10-K. The timeout change did not help because the **response body** is already short; the issue is **what** SEC returns, not connection timeout.

In [rag_sec_filing.py](rag_sec_filing.py), `WebBaseLoader` is called with `header_template={"User-Agent": "RAGSECFILLING/1.0 (Learning project; Python)"}`. That becomes the session’s only header (`session.headers = dict(header_template)`), so the request does not declare a proper bot/contact and does not send headers like `Accept-Encoding`.

## Fix

1. **Use a SEC‑compliant User-Agent**  

Set the User-Agent to a string that includes a **name and contact** (e.g. email), as in SEC’s sample:

   - Example: `RAGSECFILLING/1.0 (Learning project; AdminContact@example.com)`  
   - Or: `CompanyName AdminContact@example.com`  

Prefer a single constant (e.g. `SEC_USER_AGENT`) so it’s easy for the user to replace with their own contact.

2. **Optionally add headers SEC suggests**  

Merge the SEC‑style headers with the custom User-Agent so the session still has:

   - `Accept-Encoding: gzip, deflate`  

so SEC can send compressed responses (requests will decompress automatically).

Implementation: build `header_template` so it includes both the compliant User-Agent and `Accept-Encoding` (e.g. start from a copy of the loader’s default headers and override User-Agent), then pass it into `WebBaseLoader`.

3. **No change to timeout or to the short-document warning**  

Keep the existing timeout and the `len(document.page_content) < 20_000` warning as a sanity check.

## Implementation (concise)

**File: [rag_sec_filing.py](rag_sec_filing.py)**

- Define a constant for the SEC‑compliant User-Agent, e.g.  

`SEC_USER_AGENT = "RAGSECFILLING/1.0 (Learning project; AdminContact@example.com)"`

(User can replace `AdminContact@example.com` with a real email.)

- In `get_document()`, pass a `header_template` that includes:
  - `User-Agent`: the new constant.
  - `Accept-Encoding`: `gzip, deflate` (so the session sends browser-like headers and can receive full compressed content).
- Keep existing `requests_kwargs={"timeout": (30, 180)}` and the post-load length warning.

**Constraints**

- Keep using the same SEC URL and `WebBaseLoader`; no new dependencies.
- Do not change chunking, retrieval, or the QA chain.

## Expected outcome

- SEC receives a declared bot User-Agent with contact and returns the **full** 10-K HTML.
- Loaded document size becomes large (hundreds of thousands of characters), chunk count increases, and the revenue question can be answered from context.