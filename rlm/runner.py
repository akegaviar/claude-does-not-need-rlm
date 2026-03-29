#!/usr/bin/env python3

"""
RLM Runner — proper RLM runtime on Claude Code Max subscription.

Implements the paper's core mechanism (arXiv 2512.24601):
  1. Load documents as individual files, expose via search_all/read/ask_doc
  2. Call Claude via Agent SDK (claude-agent-sdk) for completions
  3. Parse ```repl``` code blocks from the response
  4. Execute them in the persistent namespace
  5. Feed stdout/stderr back via session resume
  6. Repeat until FINAL() or limits exceeded

The wrapper owns the loop. The REPL is real exec(). Sub-calls are real.
File-based navigation only — no raw context string in the namespace.
All billing through Max subscription (CLAUDE_CODE_OAUTH_TOKEN).

Requires: pip install claude-agent-sdk

Usage:
    python3 rlm_runner.py run -q "question" -f book.txt
    python3 rlm_runner.py run -q "question" -f book.txt --model opus --max-iter 20
"""

import asyncio
import argparse
import io
import json
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from claude_agent_sdk import query as sdk_query, ClaudeAgentOptions, ResultMessage, RateLimitEvent
from _sandbox import SandboxedTool as _SandboxedTool, safe_type as _safe_type

REPL_SCRIPT = str(Path(__file__).parent / "repl.py")

# Raised when a sub-LM call is refused by content safety filters.
# The eval harness should catch this to bail and log the query.
class ContentFilterError(RuntimeError):
    pass


class _CappedStringIO:
    """StringIO that stops accepting writes after a character limit.
    Prevents exec() code from buffering unlimited output (e.g., printing 38M chars)."""

    def __init__(self, max_chars):
        self._buf = io.StringIO()
        self._max = max_chars
        self._total = 0
        self._truncated = False

    def write(self, s):
        if self._truncated:
            return len(s)  # silently discard
        remaining = self._max - self._total
        if len(s) <= remaining:
            self._buf.write(s)
            self._total += len(s)
        else:
            self._buf.write(s[:remaining])
            self._total = self._max
            self._truncated = True
        return len(s)

    def getvalue(self):
        val = self._buf.getvalue()
        if self._truncated:
            val += f"\n...(output truncated at {self._max} chars)"
        return val

    def flush(self):
        pass

# ---------------------------------------------------------------------------
# System prompt — adapted from upstream rlm/utils/prompts.py
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """\
You are tasked with answering a query with associated context. You can access, transform, \
and analyze this context interactively in a REPL environment that can recursively query \
sub-LLMs, which you are strongly encouraged to use as much as possible. You will be \
queried iteratively until you provide a final answer.

## REPL Environment

The REPL is initialized with:

**Documents:**
- `context_dir` — directory containing all document files
- `context_file` — path to the first file on disk
- `context_file_0`, `context_file_1`, ... — paths to all files
- `num_files` — total number of document files

**Navigation tools** (operate on files on disk, return dicts):
- `index(file)` → structure and sections of a file
- `search(file, query="terms")` → paragraph-level keyword search with match counts and previews
- `read(file, start=0, end=200)` → read a line range (max 200 lines per call)
- `ask_doc(file, question, start=0, end=200)` → read a range + ask sub-LM. Returns {"answer", "evidence", "lines"}.
- `ask_search(file, query, question)` → search within a file for query terms, extract top \
matching paragraphs, ask sub-LM. Returns {"answer", "evidence", "lines"}. **Best for targeted extraction.**
- `chunk(file, max_chars=50000)` → split file into chunk files
- `aggregate(findings_dir)` → merge per-chunk findings

**Sub-LM calls:**
- `llm_query(prompt)` — single LM call (~500K char capacity). Use for extraction, \
summarization, Q&A over a chunk. Fast and lightweight.
- `llm_query_batched(prompts)` — concurrent llm_query calls. Returns list[str] in order. \
Much faster than sequential calls for independent queries.
- `llm_query_structured(prompt, schema)` — LM call returning JSON matching schema dict.
- `rlm_query(prompt, context=None)` — recursive child RLM with its own REPL and iteration \
loop. Use when a subtask requires multi-step reasoning or code execution. Optional context arg.
- `rlm_query_batched(prompts, contexts=None)` — concurrent child RLMs.

**Completion (already defined — do NOT redefine these):**
- `FINAL(answer)` — call when done. Ends the loop. Just call it: `FINAL("your answer")`
- `FINAL_VAR(name)` — return a REPL variable as final answer. Create the variable in a \
```repl``` block FIRST, then call FINAL_VAR in a SEPARATE response.
- `SHOW_VARS()` — list variables in the namespace.

**Available imports:** json, re, collections, math, statistics, itertools, functools, \
operator, string, textwrap, difflib, datetime, copy, pprint, csv, io.
**Blocked:** open(), eval(), exec(), compile(), input(), os, glob.
**No internet access:** There is no `web_search`, `fetch_url`, `requests`, or `urllib`. \
All information is in the document files on disk.

**When to use llm_query vs rlm_query:**
- `llm_query`: simple one-shot tasks — extracting info from a chunk, summarizing text, \
answering a factual question, classifying content.
- `rlm_query`: subtasks needing deeper thinking — multi-step reasoning, solving a \
sub-problem that needs its own REPL and iteration, tasks where a single LLM call is not enough.

## Strategy — Search, Read, Delegate

You are strongly encouraged to use `llm_query`, `ask_doc`, and `llm_query_batched` \
as much as possible — they process text in a separate context that does not consume \
your iteration budget.

**You must break problems into digestible components** — search for relevant documents, \
read them, and delegate analysis to sub-LMs. Use the REPL to write a **programmatic \
strategy** that uses these LLM calls to solve the problem.

Example — search, then targeted extraction:
```repl
# Search for relevant documents
results = search_all(query="Gryffindor House Cup")
for r in results["results"][:5]:
    print(f"{{r['filename']}}: {{r['preview'][:200]}}")
```

```repl
# ask_search: search within a doc + ask sub-LM on matching paragraphs only
result = ask_search(context_file_0, "House Cup winner", "Did Gryffindor win the House Cup?")
print(result)  # {{"answer": "...", "evidence": "...", "lines": "..."}}
```

Example — extract from multiple files:
```repl
results = search_all(query="Gryffindor House Cup")
for r in results["results"][:5]:
    result = ask_search(r["file"], "House Cup winner", "Did Gryffindor win?")
    print(f"{{r['filename']}}: {{result}}")
```

## Completion Rules

You have a LIMITED iteration budget. The wrapper will tell you which iteration you are on.

- You MUST call `FINAL(answer)` when you have enough information to answer. Do NOT keep \
analyzing after you have the answer.
- Call FINAL in a ```repl``` block: `FINAL("your answer here")`
- FINAL() must be in its OWN repl block — never combine it with exploration or analysis code.
- Only `FINAL()` ends the loop — print() is for intermediate results, not final answers.
- Do NOT answer from memory — you MUST search the documents via REPL first.
- **Numeric answers:** If the number is explicitly stated in the text, extract that exact \
number. If it must be derived (date differences, counts, sums), compute it in Python \
code in the REPL — never do arithmetic in prose.

Think step by step carefully, plan, and execute this plan immediately in your response \
— do not just say "I will do this" or "I will do that". Output to the REPL environment \
and sub-LMs as much as possible. Remember to explicitly answer the original query in \
your final answer.

Write ```repl``` code now."""


# System prompt for large context (>50 files).
# Surfaces file navigation tools and search_all for cross-file retrieval.
# The context is spread across individual files in context_dir — the model
# navigates via search_all, search, read, and llm_query on specific docs.
SYSTEM_PROMPT_LARGE_CONTEXT = """\
You are tasked with answering a query using a large corpus of documents. You can access, \
transform, and analyze these documents interactively in a REPL environment. You will be \
queried iteratively until you provide a final answer.

## REPL Environment

The REPL is initialized with:

**Documents:**
- `context_dir` — directory containing all document files (each is a separate .txt file)
- `num_files` — total number of document files

**File navigation tools** (operate on individual files, return dicts):
- `search_all(query="terms")` → search ALL files in context_dir. Returns top matches \
across the entire corpus with file paths, match counts, and previews. **Start here.**
- `search(file, query="terms")` → search a specific file for matching paragraphs
- `read(file, start=0, end=200)` → read a line range from a file (max 200 lines)
- `ask_doc(file, question, start=0, end=200)` → read a file section and ask a sub-LM. \
Returns {"answer", "evidence", "lines"} — **use this instead of read() + print()**.
- `ask_search(file, query, question)` → search within a file for query terms, extract top \
matching paragraphs, ask sub-LM. Returns {"answer", "evidence", "lines"}. **Best for targeted extraction.**
- `index(file)` → structural map of a file (sections, line counts, preview)
- `chunk(file, max_chars=50000)` → split a file into chunk files on disk
- `aggregate(findings_dir)` → merge per-chunk findings

**Sub-LM calls:**
- `llm_query(prompt)` — single LM call. Use for extraction, summarization, Q&A over \
a specific document or chunk. Keep prompts under 200K chars.
- `llm_query_batched(prompts)` — concurrent llm_query calls. Returns list[str] in order. \
Much faster than sequential calls for independent queries.
- `llm_query_structured(prompt, schema)` — LM call returning JSON matching schema dict.
- `rlm_query(prompt, context=None)` — recursive child RLM with its own REPL and iteration \
loop. Use when a subtask requires multi-step reasoning or code execution.
- `rlm_query_batched(prompts, contexts=None)` — concurrent child RLMs.

**Completion (already defined — do NOT redefine these):**
- `FINAL(answer)` — call when done. Ends the loop. Just call it: `FINAL("your answer")`
- `FINAL_VAR(name)` — return a REPL variable as final answer. Create the variable in a \
```repl``` block FIRST, then call FINAL_VAR in a SEPARATE response.
- `SHOW_VARS()` — list variables in the namespace.

**Available imports:** json, re, collections, math, statistics, itertools, functools, \
operator, string, textwrap, difflib, datetime, copy, pprint, csv, io.
**Blocked:** open(), eval(), exec(), compile(), input(), os, glob.
**No internet access.** All information is in the document files.

## Strategy — Search, Read, Delegate

You have a large corpus of documents. You are strongly encouraged to use `llm_query` \
and `llm_query_batched` as much as possible — they process text in a separate context \
that does not consume your iteration budget. Your own context window is limited; \
sub-LM calls are disposable and cheap.

**Step 1: Search.** Use `search_all(query="distinctive terms")` to find which documents \
are relevant. Use specific named entities from the query (names, places, dates, \
organizations) as search terms — these are far more selective than generic words.

**Step 2: Read into a variable.** Use `doc = read(file, start, end)` to load document \
text into a variable. Do NOT print large amounts of raw text — it wastes your context.

**Step 3: Delegate to sub-LMs.** Pass the document text to `llm_query()` for analysis. \
The sub-LM can handle up to ~200K chars. Only print the short answer that comes back.

**Step 4: Iterate.** If your first search didn't find the answer, try different search \
terms. Decompose multi-hop questions into sub-questions and search for each.

Example — search, then targeted extraction:
```repl
# Search across all documents
results = search_all(query="Routledge 2018 co-edited")
for r in results["results"][:5]:
    print(f"{{r['filename']}}: {{r['preview'][:200]}}")
```

```repl
# ask_search: search within a doc + ask sub-LM on matching paragraphs only
result = ask_search("doc_12345.txt", "Routledge co-edited", "Who co-edited the 2018 Routledge book?")
print(result)  # {{"answer": "...", "evidence": "...", "lines": "..."}}
```

```repl
# ask_doc: read a fixed range + ask sub-LM (when you know the line range)
result = ask_doc("doc_12345.txt", "Who co-edited the 2018 Routledge book?", start=0, end=200)
print(result)  # {{"answer": "...", "evidence": "...", "lines": "..."}}
```

Example — extract from multiple documents:
```repl
results = search_all(query="award winner 2011 born")
for r in results["results"][:5]:
    result = ask_search(r["file"], "award winner born", "Extract: author name, birthplace, award won.")
    print(f"{{r['filename']}}: {{result}}")
```

**NEVER do any of these:**
- `print(doc["text"])` or `print(doc["text"][:N])` — printing raw document text wastes \
your limited context. Use `ask_search()`, `ask_doc()`, or `llm_query()` instead.
- Do not try to load or concatenate all documents into a single string.

## Completion Rules

You have a LIMITED iteration budget. The wrapper will tell you which iteration you are on.

- You MUST call `FINAL(answer)` when you have enough information. Do NOT keep analyzing.
- Call FINAL in a ```repl``` block: `FINAL("your answer here")`
- FINAL() must be in its OWN repl block — never combine it with exploration code.
- Only `FINAL()` ends the loop — print() is for intermediate results, not final answers.
- Do NOT answer from memory — you MUST search the documents via REPL first.
- **Numeric answers:** If the number is explicitly stated in the text, extract that exact \
number. If it must be derived (date differences, counts, sums), compute it in Python \
code in the REPL — never do arithmetic in prose.

Think step by step carefully, plan, and execute this plan immediately in your response \
— do not just say "I will do this". Write ```repl``` code now."""


# ---------------------------------------------------------------------------
# Claude completion via Agent SDK
# ---------------------------------------------------------------------------

_DEBUG = True  # Set via --debug flag

def _dbg(msg):
    if _DEBUG:
        print(f"[DBG {time.strftime('%H:%M:%S')}] {msg}", file=sys.__stderr__)


async def _claude_call_async(prompt, model="sonnet", session_id=None,
                              system_prompt=None, json_schema=None, timeout=300,
                              disable_tools=False, effort=None):
    """Async implementation — called by claude_call()."""
    kwargs = {"model": model}
    # Remove all tools from context — model produces pure text with ```repl``` blocks.
    # Previously used allowed_tools=[] (tools visible but not approved), which caused
    # 70-100 internal SDK messages per call as the model tried to use tools repeatedly.
    # tools=[] completely removes tools from the model's context.
    kwargs["tools"] = []
    if system_prompt:
        kwargs["system_prompt"] = system_prompt
    if session_id:
        kwargs["resume"] = session_id
    if effort:
        kwargs["effort"] = effort
    if json_schema:
        kwargs["extra_args"] = {"json-schema": json.dumps(json_schema)}

    options = ClaudeAgentOptions(**kwargs)
    call_start = time.time()
    prompt_preview = str(prompt)[:80].replace('\n', ' ')
    _dbg(f"SDK call start: model={model} session={session_id is not None} "
         f"prompt={len(str(prompt))}chars [{prompt_preview}...]")

    async def _run():
        result = None
        msg_count = 0
        async for message in sdk_query(prompt=prompt, options=options):
            msg_count += 1
            msg_type = type(message).__name__
            elapsed = time.time() - call_start
            if isinstance(message, ResultMessage):
                usage = getattr(message, 'usage', None) or {}
                in_new = usage.get('input_tokens', 0)
                in_cached = usage.get('cache_read_input_tokens', 0)
                in_create = usage.get('cache_creation_input_tokens', 0)
                out_tok = usage.get('output_tokens', 0)
                total_in = in_new + in_cached + in_create
                cost = getattr(message, 'total_cost_usd', None)
                _dbg(f"SDK ResultMessage after {elapsed:.1f}s (msg#{msg_count}): "
                     f"is_error={message.is_error} result={len(message.result or '')}chars "
                     f"ctx={total_in}tok({in_new}+{in_cached}cached+{in_create}new_cache) "
                     f"out={out_tok} cost=${cost or 0:.4f}")
                if message.is_error:
                    raise RuntimeError(
                        f"Claude API error: {(message.result or 'unknown')[:300]}")
                structured = message.structured_output
                text = message.result or ""
                result = (structured if structured is not None else text), message.session_id, usage
            elif isinstance(message, RateLimitEvent):
                info = message.rate_limit_info
                _dbg(f"SDK msg#{msg_count} RateLimitEvent after {elapsed:.1f}s: "
                     f"status={info.status} type={info.rate_limit_type} "
                     f"utilization={info.utilization} resets_at={info.resets_at}")
            else:
                # Log ALL messages — we need to see what happens in the gap
                extra = ""
                if hasattr(message, 'result'):
                    extra = f" result={len(str(message.result or ''))}chars"
                if hasattr(message, 'duration_ms'):
                    extra += f" duration={message.duration_ms}ms"
                if hasattr(message, 'duration_api_ms'):
                    extra += f" api={message.duration_api_ms}ms"
                _dbg(f"SDK msg#{msg_count} type={msg_type} after {elapsed:.1f}s{extra}")
        if result is None:
            raise RuntimeError("No ResultMessage received from Claude SDK")
        _dbg(f"SDK call done: {time.time() - call_start:.1f}s total, {msg_count} messages")
        return result

    return await asyncio.wait_for(_run(), timeout=timeout)


def claude_call(prompt, model="sonnet", session_id=None, system_prompt=None,
                json_schema=None, timeout=300, disable_tools=False, effort=None):
    """Call Claude via Agent SDK. Returns (response_text, session_id, usage_dict).

    Args:
        system_prompt: Custom system prompt (replaces default Claude Code prompt).
        json_schema: JSON Schema dict — forces structured output.
        disable_tools: If True, removes all tools from model context (use for sub-LM calls).
        effort: Reasoning effort level ("low", "medium", "high", "max"). Sonnet/Opus 4.6 only.
    """
    _dbg(f"claude_call: model={model} effort={effort} timeout={timeout}s prompt={len(str(prompt))}chars")
    try:
        result = asyncio.run(_claude_call_async(
            prompt, model, session_id, system_prompt, json_schema, timeout,
            disable_tools, effort))
        _dbg(f"claude_call: success, response={len(str(result[0]))}chars")
        return result  # (text, session_id, usage_dict)
    except TimeoutError:
        _dbg(f"claude_call: TIMEOUT after {timeout}s")
        raise
    except Exception as e:
        _dbg(f"claude_call: ERROR {type(e).__name__}: {e}")
        raise


# ---------------------------------------------------------------------------
# Code parsing
# ---------------------------------------------------------------------------

def parse_repl_blocks(text):
    """Parse ```repl``` code blocks only (matches upstream rlm/utils/parsing.py:14)."""
    return re.findall(r'```repl\s*\n(.*?)```', text, re.DOTALL)


def find_final_var_text(text):
    """Parse FINAL_VAR(...) from plain text, anchored to start of line.

    Matches upstream (rlm/utils/parsing.py:43): checks FINAL_VAR before FINAL.
    Returns the variable name string, or None if not found.
    """
    no_code = re.sub(r'```.*?```', '', text, flags=re.DOTALL)
    m = re.search(r'^\s*FINAL_VAR\((.*?)\)', no_code, re.MULTILINE | re.DOTALL)
    if not m:
        return None
    return m.group(1).strip().strip('"').strip("'")


def find_final_text(text):
    """Parse FINAL(...) from plain text, anchored to start of line.

    Matches upstream (rlm/utils/parsing.py:63): only triggers when FINAL(
    appears at the start of a line (optionally preceded by whitespace).
    Uses balanced paren matching for content to handle nested parens/quotes.
    """
    no_code = re.sub(r'```.*?```', '', text, flags=re.DOTALL)
    # Must be at start of a line — prevents false positives from prose mentions
    m = re.search(r'^\s*FINAL\(', no_code, re.MULTILINE)
    if not m:
        return None
    # Balance parentheses from the opening paren
    start = m.end()  # position after "FINAL("
    depth = 1
    i = start
    in_str = None
    while i < len(no_code) and depth > 0:
        c = no_code[i]
        if in_str:
            if c == in_str and no_code[i-1:i] != '\\':
                in_str = None
        elif c in ('"', "'"):
            in_str = c
        elif c == '(':
            depth += 1
        elif c == ')':
            depth -= 1
        i += 1
    if depth != 0:
        return None
    content = no_code[start:i-1].strip()
    # Strip outer quotes if present
    if len(content) >= 2 and content[0] == content[-1] and content[0] in ('"', "'"):
        content = content[1:-1]
    return content


# ---------------------------------------------------------------------------
# Safe builtins (matches upstream rlm/environments/local_repl.py)
# ---------------------------------------------------------------------------

_SAFE_BUILTINS = {
    "print": print, "len": len, "str": str, "int": int, "float": float,
    "list": list, "dict": dict, "set": set, "tuple": tuple, "bool": bool,
    "type": _safe_type, "isinstance": isinstance, "enumerate": enumerate,
    "zip": zip, "map": map, "filter": filter, "sorted": sorted,
    "reversed": reversed, "range": range, "min": min, "max": max,
    "sum": sum, "abs": abs, "round": round, "any": any, "all": all,
    "pow": pow, "chr": chr, "ord": ord, "repr": repr, "format": format,
    "hasattr": hasattr, "getattr": getattr, "setattr": setattr,
    "iter": iter, "next": next, "slice": slice, "callable": callable,
    "bytes": bytes, "bytearray": bytearray, "complex": complex,
    "hash": hash, "id": id, "dir": dir, "vars": vars,
    "object": object, "super": super, "property": property,
    "Exception": Exception, "ValueError": ValueError, "TypeError": TypeError,
    "KeyError": KeyError, "IndexError": IndexError, "RuntimeError": RuntimeError,
    "FileNotFoundError": FileNotFoundError, "StopIteration": StopIteration,
    "AttributeError": AttributeError, "ImportError": ImportError,
}

# Blocked builtins — clear error messages so the model knows what to use instead
def _blocked_open(*a, **kw):
    raise RuntimeError("open() is blocked. Use navigation tools (search_all, read, ask_doc) instead.")

def _blocked_input(*a, **kw):
    raise RuntimeError("input() is blocked. No interactive input in REPL environment.")

def _blocked_eval(*a, **kw):
    raise RuntimeError("eval() is blocked.")

def _blocked_exec(*a, **kw):
    raise RuntimeError("exec() is blocked.")

def _blocked_compile(*a, **kw):
    raise RuntimeError("compile() is blocked.")

_SAFE_BUILTINS.update({
    "open": _blocked_open, "input": _blocked_input,
    "eval": _blocked_eval, "exec": _blocked_exec, "compile": _blocked_compile,
    "globals": None, "locals": None,
})

# Allowed imports — model can `import` these but nothing else
_ALLOWED_IMPORTS = {
    "json", "re", "collections", "math", "statistics", "itertools",
    "functools", "operator", "string", "textwrap", "difflib",
    "datetime", "copy", "pprint", "csv",
    # NOTE: `io` deliberately excluded — io.open() bypasses the open() block.
    # StringIO is pre-injected below for model use.
}

def _safe_import(name, *args, **kwargs):
    """Restricted __import__ that only allows safe stdlib modules."""
    if name not in _ALLOWED_IMPORTS:
        raise ImportError(f"Import not allowed: {name}. Allowed: {sorted(_ALLOWED_IMPORTS)}")
    return __import__(name, *args, **kwargs)

_SAFE_BUILTINS["__import__"] = _safe_import

# Pre-injected modules — available without explicit import
import collections as _collections
_PREINJECTED_MODULES = {
    "json": json,
    "re": re,
    "collections": _collections,
    "math": __import__("math"),
    "StringIO": io.StringIO,  # io module blocked, but StringIO available directly
}


# ---------------------------------------------------------------------------
# RLM Runner
# ---------------------------------------------------------------------------

class RLMRunner:
    """
    The paper's core loop: wrapper calls model → parses code → exec() → feeds
    result back → repeats. The wrapper owns the loop mechanically.
    """

    def __init__(self, model="sonnet", sub_model="haiku",
                 root_effort=None, sub_effort=None, root_timeout=900,
                 max_iterations=50, max_depth=2, depth=0, verbose=True):
        self.model = model
        self.sub_model = sub_model
        self.root_effort = root_effort  # effort for Root LM (None = SDK default)
        self.sub_effort = sub_effort    # effort for Sub-LMs (None = SDK default; Haiku doesn't support it)
        self.root_timeout = root_timeout  # timeout per Root LM call (SDK internal messages eat into this)
        self.max_iterations = max_iterations
        self.max_depth = max_depth
        self.depth = depth
        self.verbose = verbose

        self.session_id = None
        self._final_answer = None
        self._namespace = {}
        self._file_backups = {}
        self._trajectory = []
        self.iterations_used = 0
        self.root_usage = {"input_tokens": 0, "output_tokens": 0, "calls": 0}  # cumulative
        self._peak_context_tokens = 0
        self._candidate_answers = []  # tracks answers from ask_doc/ask_search for convergence
        self._search_doc_hits = {}   # filename -> count, tracks docs recurring in search_all
        self._extraction_fallback_fired = False  # only fire once
        self._sub_calls = 0          # count of sub-LM calls (llm_query, llm_query_structured)
        self._extraction_log = []    # per-extraction results for trace

        # Context window size: [1m] variants have 1M, all others 200K
        ctx_window = 1_000_000 if "[1m]" in model else 200_000
        self._compaction_threshold = int(self.COMPACTION_THRESHOLD_PCT * ctx_window)
        self._hard_context_limit = int(self.HARD_CONTEXT_PCT * ctx_window)
        self._compaction_count = 0

    # Max consecutive no-code iterations before forcing FINAL extraction
    MAX_NO_CODE = 3

    # Extraction fallback: if no structured extractions by this iteration and a doc keeps
    # recurring in search_all, auto-run ask_search on the top doc.
    EXTRACTION_FALLBACK_ITER = 12

    # Stagnation: if candidates exist but no new ones for this many iterations,
    # trigger candidate-aware force-final instead of burning more iterations.
    STAGNATION_ITERS = 10

    # Max chars for sub-LM prompts — prevents 33M+ char calls that crash the pipeline.
    # Q770 successfully used 200K char prompts, so 300K gives headroom.
    MAX_SUB_PROMPT_CHARS = 300_000

    # Compaction: when context hits this threshold, summarize and start fresh session.
    # Set at 85% of model context window (upstream default). The REPL namespace survives.
    COMPACTION_THRESHOLD_PCT = 0.85

    # Hard bail: if context exceeds this after compaction, force FINAL.
    # Set at 95% — last resort before "Prompt too long" crash.
    HARD_CONTEXT_PCT = 0.95

    def completion(self, context, question, context_files=None):
        context_files = context_files or []
        self._final_answer = None
        self._setup_namespace(context, context_files)

        # Build initial user message
        user_msg = (
            "You have not interacted with the REPL environment yet. "
            "Your next action should be to search the documents and "
            "figure out how to answer the prompt, so don't just provide a "
            "final answer yet.\n\n"
            f"Think step-by-step on what to do using the REPL environment "
            f"to answer the original prompt: "
            f'"{question}"\n\n'
            f"Use search_all, ask_search, ask_doc, and llm_query to explore the"
            f"documents. Write ```repl``` code blocks. Your next action:")
        if context_files and len(context_files) <= 50:
            user_msg += f"\n\nFiles loaded ({len(context_files)}):"
            for idx, f in enumerate(context_files):
                user_msg += f'\n  context_file_{idx} = "{f}"'
            user_msg += f'\ncontext_file = context_file_0 = "{context_files[0]}"'
        elif context_files and len(context_files) > 50:
            user_msg += (
                f"\n\n{len(context_files)} document files in context_dir = \"{self._work_dir}\"\n"
                f"Use search_all(query=\"...\") to find relevant documents."
            )

        # Per-iteration prompt
        iter_prompt = (
            f"The history before is your previous interactions with the REPL "
            f"environment. Think step-by-step on what to do to answer the "
            f'original prompt: "{question}"\n\n'
            f"Use search_all, ask_search, ask_doc, and llm_query to explore the"
            f"documents. Write ```repl``` code blocks. Your next action:")

        # Choose system prompt based on context size
        prompt = SYSTEM_PROMPT_LARGE_CONTEXT if len(context_files) > 50 else SYSTEM_PROMPT

        self._log(f"Starting (depth={self.depth}): {question[:80]}")
        response, self.session_id, usage = claude_call(
            user_msg, model=self.model, system_prompt=prompt,
            effort=self.root_effort, timeout=self.root_timeout)
        self._track_root_usage(usage)

        consecutive_no_code = 0
        has_used_repl = False

        for i in range(self.max_iterations):
            self.iterations_used = i + 1

            # Compaction check (matches upstream rlm/core/rlm.py:315-328)
            if self._should_compact():
                self._compact(question)
                # After compaction, start fresh turn with summary context
                response, self.session_id, usage = claude_call(
                    f"Your conversation was compacted (#{self._compaction_count}). "
                    f"Your REPL namespace is preserved — all variables and tools still exist. "
                    f"The variable `history` contains your previous exploration summaries. "
                    f"Continue working on: \"{question}\"\n\n"
                    f"[{i+1}/{self.max_iterations}] {iter_prompt}",
                    model=self.model, system_prompt=prompt,
                    effort=self.root_effort, timeout=self.root_timeout)
                self._track_root_usage(usage)

            self._log(f"Iteration {i+1}/{self.max_iterations}")

            # Log Root LM reasoning (text outside code blocks)
            reasoning = re.sub(r'```repl\s*\n.*?```', '[CODE]', response, flags=re.DOTALL).strip()
            if reasoning:
                self._log(f"Reasoning: {reasoning[:500]}")

            blocks = parse_repl_blocks(response)

            # --- No code path ---
            if not blocks:
                # Only accept text-level FINAL after the model has used the REPL
                if has_used_repl:
                    answer = self._check_final_in_text(response)
                    if answer is not None:
                        return answer

                consecutive_no_code += 1
                if consecutive_no_code >= self.MAX_NO_CODE:
                    self._log(f"No code for {self.MAX_NO_CODE} iterations, forcing FINAL")
                    return self._force_final(response)

                # Hard bail before no-code nudge (compaction already tried at 85%)
                if self._should_bail(200):
                    self._log("Context at hard limit, forcing FINAL")
                    return self._force_final(response)

                response, self.session_id, usage = claude_call(
                    f"[{i+1}/{self.max_iterations}] "
                    f"Please write ```repl``` code blocks to explore the documents. "
                    f"{iter_prompt}",
                    model=self.model, session_id=self.session_id,
                    effort=self.root_effort, timeout=self.root_timeout)
                self._track_root_usage(usage)
                continue

            # --- Code path ---
            consecutive_no_code = 0
            has_used_repl = True  # any code execution counts as exploration
            output, block_results = self._exec_blocks(blocks)

            # Check for FINAL in plain text surrounding code blocks
            if self._final_answer is None:
                answer = self._check_final_in_text(response)
                if answer is not None:
                    self._final_answer = answer

            self._trajectory.append({
                "iteration": i+1,
                "code_blocks": len(blocks),
                "output_chars": len(output),
                "blocks": self._last_block_details,
                "final": self._final_answer is not None,
            })

            if self._final_answer is not None:
                if not has_used_repl:
                    # Model called FINAL without exploring — reject and continue
                    self._log(f"FINAL rejected (no exploration yet)")
                    self._final_answer = None
                elif self._is_grounded(self._final_answer):
                    self._log(f"FINAL at iteration {i+1} (grounded)")
                    return self._final_answer
                else:
                    # Ungrounded FINAL — try extraction fallback before accepting
                    self._log(f"FINAL '{self._final_answer[:60]}' is ungrounded, trying fallback")
                    fallback_answer = self._try_extraction_fallback_answer(question)
                    if fallback_answer is not None:
                        self._log(f"Fallback override: '{fallback_answer}' replaces ungrounded FINAL")
                        return self._final(fallback_answer)
                    # No fallback available — accept the ungrounded answer
                    # (better than burning more iterations)
                    self._log(f"FINAL at iteration {i+1} (ungrounded, no fallback)")
                    return self._final_answer

            # Convergence check: if ask_doc/ask_search returned the same answer twice, stop
            if has_used_repl:
                converged = self._check_convergence()
                if converged is not None:
                    self._log(f"Convergence at iteration {i+1}: '{converged}' appeared twice")
                    return self._final(converged)

            # Stagnation check: if we have candidates but no new ones for N iterations,
            # the model is over-verifying. Use candidate-aware force-final instead of
            # burning more iterations.
            if (self._candidate_answers
                    and i + 1 >= 20
                    and self._iters_since_new_candidate() >= self.STAGNATION_ITERS):
                self._log(f"Stagnation at iteration {i+1}: no new candidates for "
                          f"{self.STAGNATION_ITERS} iterations, forcing FINAL")
                return self._force_final(response)

            # Extraction fallback: if model hasn't used ask_doc/ask_search by threshold,
            # auto-run on the top recurring doc and feed result back
            fallback_msg = None
            if i + 1 >= self.EXTRACTION_FALLBACK_ITER:
                fallback_msg = self._try_extraction_fallback(question)
                if fallback_msg:
                    # Check if fallback produced a convergence
                    converged = self._check_convergence()
                    if converged is not None:
                        self._log(f"Convergence from fallback at iteration {i+1}: '{converged}'")
                        return self._final(converged)

            # Build per-block feedback (matches upstream format_iteration)
            feedback_parts = []
            for code, (stdout, stderr) in zip(blocks, block_results):
                result = stdout or "(no output)"
                if stderr:
                    result += f"\nError: {stderr}"
                if len(result) > 5000:
                    result = (result[:5000]
                              + f"\n...(truncated from {len(result)} chars. "
                              f"Use llm_query() to analyze large text instead of printing it.)")
                feedback_parts.append(
                    f"Code executed:\n```python\n{code}\n```\n\nREPL output:\n{result}")
            feedback = "\n\n".join(feedback_parts)
            if len(feedback) > 20000:
                feedback = feedback[:20000] + "\n...(truncated. Use llm_query() for large text analysis.)"

            if fallback_msg:
                feedback += fallback_msg

            feedback += f"\n\n[{i+1}/{self.max_iterations}] {iter_prompt}"

            # Hard bail before sending feedback (compaction already tried at 85%)
            if self._should_bail(len(feedback)):
                self._log("Context at hard limit, forcing FINAL")
                return self._force_final(response)

            response, self.session_id, usage = claude_call(
                feedback, model=self.model, session_id=self.session_id,
                effort=self.root_effort, timeout=self.root_timeout)
            self._track_root_usage(usage)

        # Max iterations — one last attempt
        self._log("Max iterations, forcing FINAL")
        return self._force_final(response)

    def _is_grounded(self, answer):
        """Check if a FINAL answer is grounded in extraction tool results.

        An answer is grounded if:
        - Any candidate from ask_doc/ask_search matches it (case-insensitive), OR
        - No candidates exist but the answer is very short (likely from direct read)
        """
        if not self._candidate_answers:
            # No extractions happened — answer is ungrounded
            return False
        answer_norm = self._normalize_answer(answer)
        for normalized, original, *_ in self._candidate_answers:
            if normalized in answer_norm or answer_norm in normalized:
                return True
        return False

    # Minimum search_all hits before a doc qualifies for extraction fallback.
    # Prevents firing on arbitrary single-hit docs.
    MIN_FALLBACK_HITS = 3

    def _run_extraction_fallback(self, question):
        """Core fallback logic: auto-run ask_search on the top recurring doc.

        Returns the ask_search result dict, or None if fallback can't/shouldn't fire.
        Sets _extraction_fallback_fired = True on execution.
        """
        if self._extraction_fallback_fired:
            return None
        if self._candidate_answers:
            return None  # model is already using extraction tools
        if not self._search_doc_hits:
            return None  # no search_all results yet

        # Only fire on docs that have recurred enough times
        top_doc = max(self._search_doc_hits, key=self._search_doc_hits.get)
        hits = self._search_doc_hits[top_doc]
        if hits < self.MIN_FALLBACK_HITS:
            return None

        self._extraction_fallback_fired = True
        self._log(f"Extraction fallback: auto-running ask_search on {top_doc} ({hits} hits)")

        # Pick distinctive terms from the question
        words = question.split()
        terms = [w for w in words if len(w) > 3 and w.lower() not in
                 {"what", "does", "this", "that", "with", "from", "about", "which",
                  "have", "been", "were", "their", "according", "article", "says"}][:6]
        query_terms = " ".join(terms)

        result = self._t_ask_search(file=top_doc, query=query_terms, question=question)
        self._log(f"Extraction fallback result: {result}")

        if isinstance(result, dict) and result.get("answer"):
            return result
        return None

    def _try_extraction_fallback(self, question):
        """Run extraction fallback, return a feedback message string or None."""
        result = self._run_extraction_fallback(question)
        if result is None:
            return None
        return (f"\n\n**WRAPPER AUTO-EXTRACTION** (you hadn't used ask_doc/ask_search yet):\n"
                f"Result: {result}\n\n"
                f"If this answers the question, call FINAL(\"{result['answer']}\") now.")

    def _try_extraction_fallback_answer(self, question):
        """Run extraction fallback, return the answer string directly or None."""
        result = self._run_extraction_fallback(question)
        if result is None:
            return None
        return result.get("answer")

    def _build_candidate_summary(self):
        """Build a deduped candidate summary for force-final adjudication.

        Groups by normalized answer, picks the longest surface form, counts
        support, and includes one evidence quote per candidate."""
        if not self._candidate_answers:
            return ""

        # Group: normalized -> {originals, iterations, evidence}
        groups = {}
        for normalized, original, lines, iteration in self._candidate_answers:
            if normalized not in groups:
                groups[normalized] = {"originals": [], "iterations": set(), "evidence": ""}
            groups[normalized]["originals"].append(original)
            groups[normalized]["iterations"].add(iteration)

        # Add evidence from extraction log
        for entry in self._extraction_log:
            norm = entry.get("normalized", "")
            if norm in groups and entry.get("found") and entry.get("evidence"):
                if not groups[norm]["evidence"]:
                    groups[norm]["evidence"] = entry["evidence"][:100]

        # Sort by support count (descending), then recency
        ranked = sorted(groups.items(),
                        key=lambda x: (len(x[1]["iterations"]), max(x[1]["iterations"])),
                        reverse=True)

        lines = []
        for i, (normalized, info) in enumerate(ranked[:8], 1):
            longest = max(info["originals"], key=len)
            count = len(info["iterations"])
            last_iter = max(info["iterations"])
            ev = info["evidence"]
            lines.append(f"{i}. \"{longest}\" (seen in {count} iteration(s), last at iter {last_iter})"
                         + (f"\n   Evidence: \"{ev}\"" if ev else ""))

        return "\n".join(lines)

    def _force_final(self, last_response):
        """Give the model one last chance to call FINAL(), with candidate summary if available."""
        candidate_summary = self._build_candidate_summary()

        if candidate_summary:
            prompt = (
                "You are out of iterations. Here are the candidate answers extracted during your search, "
                "ranked by how often they appeared:\n\n"
                f"{candidate_summary}\n\n"
                "Pick the best-supported answer. Call FINAL(your_answer) NOW in a ```repl``` block. "
                "One line only. If none of these seem right, use your best judgment."
            )
        else:
            prompt = (
                "You are out of iterations. Call FINAL(your_answer) NOW in a ```repl``` block. "
                "One line only: FINAL(\"your best answer\"). Do not summarize or explain."
            )

        response, self.session_id, usage = claude_call(
            prompt, model=self.model, session_id=self.session_id,
            effort=self.root_effort, timeout=self.root_timeout)
        self._track_root_usage(usage)

        # Try code-level FINAL
        for code in parse_repl_blocks(response):
            self._exec_code(code)
            if self._final_answer is not None:
                return self._final_answer

        # Try text-level FINAL
        answer = self._check_final_in_text(response)
        if answer is not None:
            return answer

        # Last resort: if we have candidates, return the best-supported one
        # (same ranking as _build_candidate_summary: support count, then recency)
        if self._candidate_answers:
            groups = {}
            for norm, orig, lines, iteration in self._candidate_answers:
                if norm not in groups:
                    groups[norm] = {"iterations": set(), "originals": []}
                groups[norm]["iterations"].add(iteration)
                groups[norm]["originals"].append(orig)
            best_norm = max(groups, key=lambda n: (len(groups[n]["iterations"]), max(groups[n]["iterations"])))
            longest = max(groups[best_norm]["originals"], key=len)
            self._log(f"Force-final: returning top candidate '{longest}'")
            return longest

        # No candidates, no FINAL — return raw response
        self._log("Could not extract FINAL, returning raw response")
        return response

    # --- Namespace setup ---

    def _setup_namespace(self, context, context_files):  # context arg kept for API compat, not used
        self._namespace = {"__builtins__": _SAFE_BUILTINS.copy(), "__name__": "__main__"}
        # Pre-inject safe modules so model doesn't need __import__
        self._namespace.update(_PREINJECTED_MODULES)

        # File paths for navigation tools — backed up for scaffold restoration
        self._file_backups = {}
        self._allowed_paths = set()  # resolved paths the model may access
        # Per-run work directory for chunks/findings
        self._work_dir = Path(context_files[0]).parent if context_files else Path(".")
        self._work_dir = self._work_dir.resolve()

        # Always register allowed paths for _resolve_path validation
        for f in context_files:
            self._allowed_paths.add(str(Path(f).resolve()))

        # All document access is file-based: search_all, read, ask_doc.
        # No raw context string — it's a 35MB regex temptation for large corpora.
        self._namespace["context_dir"] = str(self._work_dir)
        self._file_backups["context_dir"] = str(self._work_dir)
        if len(context_files) <= 50:
            for i, f in enumerate(context_files):
                path = str(f)
                self._namespace[f"context_file_{i}"] = path
                self._file_backups[f"context_file_{i}"] = path
        if context_files:
            self._namespace["context_file"] = str(context_files[0])
            self._file_backups["context_file"] = str(context_files[0])
        self._namespace["num_files"] = len(context_files)

        # Navigation tools (rlm_repl.py wrappers)
        # All wrapped with _SandboxedTool to block __func__/__globals__/__self__
        self._namespace["index"] = _SandboxedTool(self._t_index)
        self._namespace["search"] = _SandboxedTool(self._t_search)
        self._namespace["search_all"] = _SandboxedTool(self._t_search_all)
        self._namespace["read"] = _SandboxedTool(self._t_read)
        self._namespace["ask_doc"] = _SandboxedTool(self._t_ask_doc)
        self._namespace["ask_search"] = _SandboxedTool(self._t_ask_search)
        self._namespace["chunk"] = _SandboxedTool(self._t_chunk)
        self._namespace["aggregate"] = _SandboxedTool(self._t_aggregate)

        # Sub-LM calls
        self._namespace["llm_query"] = _SandboxedTool(self._llm_query)
        self._namespace["llm_query_batched"] = _SandboxedTool(self._llm_query_batched)
        self._namespace["llm_query_structured"] = _SandboxedTool(self._llm_query_structured)
        self._namespace["rlm_query"] = _SandboxedTool(self._rlm_query)
        self._namespace["rlm_query_batched"] = _SandboxedTool(self._rlm_query_batched)

        # Completion
        self._namespace["FINAL"] = _SandboxedTool(self._final)
        self._namespace["FINAL_VAR"] = _SandboxedTool(self._final_var)
        self._namespace["SHOW_VARS"] = _SandboxedTool(self._show_vars)

    # --- Code execution ---

    def _exec_blocks(self, blocks):
        """Execute code blocks, returning (combined_output, [(stdout, stderr), ...])."""
        all_out = ""
        block_details = []
        block_results = []
        for code in blocks:
            stdout, stderr = self._exec_code(code)
            block_details.append({
                "code": code[:2000],  # cap for trajectory size
                "stdout": stdout[:2000] if stdout else "",
                "stderr": stderr[:500] if stderr else "",
            })
            block_results.append((stdout, stderr))
            if stdout:
                all_out += stdout
            if stderr:
                all_out += f"\nError: {stderr}\n"
            if self._final_answer is not None:
                break
            # Stop on errors — let the model see the feedback and adjust
            if stderr:
                break
        # Fallback: if model redefined FINAL() and called its own version,
        # self._final_answer is None but the code contains FINAL("answer").
        # Extract the argument from the code text.
        if self._final_answer is None:
            for code in blocks:
                m = re.search(r'(?<!def\s)FINAL\(["\'](.+?)["\']\)', code)
                if m:
                    self._final_answer = m.group(1)
                    self._log(f"FINAL extracted from code text: {self._final_answer}")
                    break
        self._last_block_details = block_details
        return all_out, block_results

    # Reserved names that scaffold restoration protects
    # (matches upstream rlm/environments/local_repl.py:504)
    _SCAFFOLD = {
        "context_file", "context_dir", "num_files",
        "llm_query", "llm_query_batched",
        "llm_query_structured", "rlm_query", "rlm_query_batched",
        "FINAL", "FINAL_VAR", "SHOW_VARS",
        "index", "search", "search_all", "read", "ask_doc", "ask_search", "chunk", "aggregate",
    }

    # Max chars captured per exec() call — prevents 38M char print() from eating memory
    MAX_EXEC_OUTPUT = 50000

    def _exec_code(self, code):
        code_preview = code[:80].replace('\n', ' | ')
        _dbg(f"exec_code: [{code_preview}...]")
        start = time.time()
        old_out, old_err = sys.stdout, sys.stderr
        out_buf, err_buf = _CappedStringIO(self.MAX_EXEC_OUTPUT), io.StringIO()
        try:
            sys.stdout, sys.stderr = out_buf, err_buf
            exec(code, self._namespace)
        except Exception as e:
            err_buf.write(f"{type(e).__name__}: {e}")
        finally:
            sys.stdout, sys.stderr = old_out, old_err
        self._restore_scaffold()
        stdout, stderr = out_buf.getvalue(), err_buf.getvalue()
        _dbg(f"exec_code done: {time.time()-start:.1f}s, stdout={len(stdout)}chars, stderr={len(stderr)}chars")
        return stdout, stderr

    def _restore_scaffold(self):
        """Restore reserved names after exec() to prevent model code from
        corrupting the environment. Matches upstream _restore_scaffold()
        (rlm/environments/local_repl.py:504)."""
        restore = {
            "llm_query": _SandboxedTool(self._llm_query),
            "llm_query_batched": _SandboxedTool(self._llm_query_batched),
            "llm_query_structured": _SandboxedTool(self._llm_query_structured),
            "rlm_query": _SandboxedTool(self._rlm_query),
            "rlm_query_batched": _SandboxedTool(self._rlm_query_batched),
            "FINAL": _SandboxedTool(self._final),
            "FINAL_VAR": _SandboxedTool(self._final_var),
            "SHOW_VARS": _SandboxedTool(self._show_vars),
            "index": _SandboxedTool(self._t_index),
            "search": _SandboxedTool(self._t_search),
            "search_all": _SandboxedTool(self._t_search_all),
            "read": _SandboxedTool(self._t_read),
            "ask_doc": _SandboxedTool(self._t_ask_doc),
            "ask_search": _SandboxedTool(self._t_ask_search),
            "chunk": _SandboxedTool(self._t_chunk),
            "aggregate": _SandboxedTool(self._t_aggregate),
        }
        for name, val in restore.items():
            self._namespace[name] = val
        # Restore file paths (context_file, context_file_0, etc.)
        for name, val in self._file_backups.items():
            self._namespace[name] = val
        # Restore pre-injected modules (json, re, collections, math)
        self._namespace.update(_PREINJECTED_MODULES)

    # --- Navigation tools ---

    def _resolve_path(self, filepath):
        """Resolve a file path, trying basename resolution against context_dir.

        Haiku frequently passes bare filenames like "doc_93372.txt" instead of
        full paths. This resolves them relative to context_dir automatically.

        Returns (resolved_path_str, error_str). One of them is always None.
        """
        p = Path(filepath)
        # If it exists as-is and is allowed, use it directly
        if p.exists():
            resolved = p.resolve()
            if str(resolved) in self._allowed_paths:
                return str(resolved), None
            try:
                resolved.relative_to(self._work_dir)
                return str(resolved), None
            except ValueError:
                return None, f"Path not allowed: {filepath}"

        # Try resolving bare filename against context_dir
        candidate = self._work_dir / p.name
        if candidate.exists():
            resolved = candidate.resolve()
            if str(resolved) in self._allowed_paths:
                return str(resolved), None
            try:
                resolved.relative_to(self._work_dir)
                return str(resolved), None
            except ValueError:
                pass

        # Try the path as relative to context_dir
        candidate = self._work_dir / p
        if candidate.exists():
            resolved = candidate.resolve()
            try:
                resolved.relative_to(self._work_dir)
                return str(resolved), None
            except ValueError:
                pass

        return None, f"File not found: {filepath} (also tried {self._work_dir / p.name})"

    def _repl(self, *args):
        proc = subprocess.run([sys.executable, REPL_SCRIPT] + list(args),
                              capture_output=True, text=True, timeout=60)
        try:
            return json.loads(proc.stdout)
        except json.JSONDecodeError:
            return {"error": proc.stderr.strip()[:300] or proc.stdout[:300]}

    def _t_index(self, *files):
        resolved = []
        for f in files:
            path, err = self._resolve_path(f)
            if err:
                return {"error": err}
            resolved.append(path)
        return self._repl("index", *resolved)

    def _t_search(self, *files, query=""):
        resolved = []
        for f in files:
            path, err = self._resolve_path(f)
            if err:
                return {"error": err}
            resolved.append(path)
        return self._repl("search", *resolved, "--query", query)

    def _t_search_all(self, query, max_results=20):
        """Search all .txt files in context_dir for matching paragraphs."""
        result = self._repl("search_all", str(self._work_dir), "--query", query,
                            "--max-results", str(max_results))
        # Track which docs appear per search call (not per result row) for extraction
        # fallback. One search_all call can return multiple rows from the same file;
        # we count unique files per call to avoid premature fallback triggering.
        if isinstance(result, dict) and "results" in result:
            seen_this_call = set()
            for r in result["results"]:
                fn = r.get("filename", "")
                if fn and fn not in seen_this_call:
                    seen_this_call.add(fn)
                    self._search_doc_hits[fn] = self._search_doc_hits.get(fn, 0) + 1
        return result

    def _t_read(self, file, start=0, end=200):
        path, err = self._resolve_path(file)
        if err:
            return {"error": err}
        return self._repl("read", path, "--start", str(start), "--end", str(end))

    @staticmethod
    def _normalize_answer(text):
        """Aggressively normalize an extraction answer for convergence comparison.

        Strips articles, possessives, leading names/titles, punctuation, and
        extracts the core noun phrase so that variants like:
          "Vuyokazi, the school's secretary"
          "school's secretary"
          "School secretary"
          "Secretary"
        all collapse to "secretary".
        """
        import re as _re
        s = text.strip().lower()
        # Remove leading "the article says/states..." preambles
        s = _re.sub(r'^(the\s+)?(article|document|text)\s+(says|states|mentions|indicates)\s+(that\s+)?', '', s)
        # Remove leading proper names followed by comma or "is" (e.g., "Vuyokazi, the school's...")
        s = _re.sub(r'^[A-Za-z]+[,]\s*', '', s)
        # Remove articles and possessives
        s = _re.sub(r"\b(the|a|an|school's|school|their|its|our|his|her)\b", '', s)
        # Remove extra whitespace and punctuation
        s = _re.sub(r'[^\w\s]', ' ', s)
        s = ' '.join(s.split()).strip()
        return s

    def _iters_since_new_candidate(self):
        """Return how many iterations since a genuinely new normalized answer appeared.

        Repeated extractions of the same answer don't count — only the first
        occurrence of each distinct normalized answer matters."""
        if not self._candidate_answers:
            return 0
        seen = set()
        last_new_iter = 0
        for norm, orig, lines, iteration in self._candidate_answers:
            if norm not in seen:
                seen.add(norm)
                last_new_iter = max(last_new_iter, iteration)
        return self.iterations_used - last_new_iter

    def _track_candidate(self, result):
        """Record a candidate answer from ask_doc/ask_search for convergence detection.
        Stores (normalized, original, file, lines) tuples. Also logs to extraction trace.
        Skips results where found=false."""
        if not isinstance(result, dict):
            return
        found = result.get("found", True)  # default True for backward compat
        original = (result.get("answer") or "").strip()
        self._extraction_log.append({
            "answer": original,
            "found": found,
            "normalized": self._normalize_answer(original) if original else "",
            "evidence": (result.get("evidence") or "")[:150],
            "lines": result.get("lines", ""),
            "iteration": self.iterations_used,
        })
        if not found or not original:
            return
        normalized = self._normalize_answer(original)
        if not normalized:
            return
        file_ref = result.get("lines", "")
        self._candidate_answers.append((normalized, original, file_ref, self.iterations_used))

    def _check_convergence(self):
        """Return the converged answer if the last 2 non-conflicted extraction
        iterations agree, else None. Returns the original-cased answer.

        This is a stability rule, not a plurality rule: any different answer
        resets the streak. A, B, A does NOT converge (B broke the streak),
        but A, B, A, A does (last 2 agree).

        Rules:
        - Iterations with multiple distinct normalized answers (same-iteration
          conflict) are excluded entirely — the model was uncertain.
        - Among remaining iterations, check if the last 2 produced the same
          normalized answer. If so, converge.
        - A different answer between two agreements resets the streak.
        """
        if len(self._candidate_answers) < 2:
            return None

        # Find iterations with conflicting answers — exclude them entirely
        iter_answers = {}  # iteration -> set of normalized answers
        for normalized, original, lines, iteration in self._candidate_answers:
            if iteration not in iter_answers:
                iter_answers[iteration] = set()
            iter_answers[iteration].add(normalized)
        conflicted_iters = {it for it, answers in iter_answers.items() if len(answers) > 1}

        # Build ordered list of (iteration, normalized, original) from non-conflicted
        # iterations. Multiple candidates in the same non-conflicted iteration share
        # the same normalized answer (by definition), so just take the last one.
        iter_to_answer = {}  # iteration -> (normalized, original)
        for normalized, original, lines, iteration in self._candidate_answers:
            if iteration in conflicted_iters:
                continue
            iter_to_answer[iteration] = (normalized, original)

        if len(iter_to_answer) < 2:
            return None

        # Check if the last 2 non-conflicted iterations agree
        sorted_iters = sorted(iter_to_answer.keys())
        last_norm, last_orig = iter_to_answer[sorted_iters[-1]]
        prev_norm, prev_orig = iter_to_answer[sorted_iters[-2]]

        if last_norm == prev_norm:
            # Prefer the longest original form — "Genetics Nepal Pvt. Ltd" over
            # "Genetics Nepal" when both normalize to the same string.
            longest = max(
                (orig for norm, orig, _, _ in self._candidate_answers if norm == last_norm),
                key=len,
            )
            return longest
        return None

    # Alias maps for permissive kwarg handling — Haiku uses doc_id=, docname=, etc.
    _FILE_ALIASES = {"file", "doc", "docname", "doc_id", "path", "filename"}
    _QUESTION_ALIASES = {"question", "q", "query"}
    _QUERY_ALIASES = {"query", "terms", "keyword", "search", "search_query"}

    @staticmethod
    def _extract_kwarg(kwargs, aliases, default=None):
        """Extract a value from kwargs using any of the alias names."""
        for alias in aliases:
            if alias in kwargs:
                return kwargs.pop(alias)
        return default

    def _resolve_file_arg(self, file_arg):
        """Resolve a file argument that might be a string path, numeric ID, or search_all result dict."""
        if isinstance(file_arg, dict):
            # Accept a search_all result dict directly — extract the "file" key
            file_arg = file_arg.get("file") or file_arg.get("filename") or file_arg.get("path")
            if not file_arg:
                return None, "Could not extract file path from dict. Expected 'file' key."
        # Handle numeric doc IDs: 93372 → "doc_93372.txt"
        if isinstance(file_arg, (int, float)):
            file_arg = f"doc_{int(file_arg)}.txt"
        else:
            file_arg = str(file_arg)
            # Also handle string numeric IDs: "93372" → "doc_93372.txt"
            if file_arg.isdigit():
                file_arg = f"doc_{file_arg}.txt"
        return file_arg, None

    _ASK_DOC_SCHEMA = {
        "type": "object",
        "properties": {
            "found": {"type": "boolean", "description": "true if the text contains the answer, false if not"},
            "answer": {"type": "string", "description": "The exact answer as it appears in the text — preserve full names, titles, suffixes (e.g. 'Pvt. Ltd', 'Inc.', 'Jr.'). Empty string if not found."},
            "evidence": {"type": "string", "description": "Key quote from the text supporting the answer (max ~100 chars). Empty string if not found."},
        },
        "required": ["found", "answer", "evidence"],
    }

    def _t_ask_doc(self, file=None, question=None, start=0, end=200, **kwargs):
        """Read a document section and ask a sub-LM a question about it.

        Combines read() + llm_query_structured() in one call. Returns a small
        dict {"answer": "...", "evidence": "..."} — only this enters root context.
        The document text stays in the sub-LM's disposable context.

        Accepts flexible kwargs: file/doc/docname/doc_id/path, question/q.
        Also accepts a search_all result dict as the file argument.
        """
        # Resolve aliases
        file = file or self._extract_kwarg(kwargs, self._FILE_ALIASES)
        question = question or self._extract_kwarg(kwargs, self._QUESTION_ALIASES)
        if not file:
            return {"error": "ask_doc requires a file path. Usage: ask_doc(file, question)"}
        if not question:
            return {"error": "ask_doc requires a question. Usage: ask_doc(file, question)"}
        file_str, err = self._resolve_file_arg(file)
        if err:
            return {"error": err}

        doc = self._t_read(file_str, start, end)
        if isinstance(doc, dict) and "error" in doc:
            return doc["error"]
        text = doc.get("text", "") if isinstance(doc, dict) else str(doc)
        if not text.strip():
            return {"answer": "", "evidence": "", "error": "no text found in that range"}
        lines_range = doc.get("range", f"{start}-{end}") if isinstance(doc, dict) else f"{start}-{end}"
        result = self._llm_query_structured(
            f"Answer this question based ONLY on the document text below. "
            f"Set found=true and extract the exact answer as it appears in the text "
            f"(preserve full names, titles, suffixes like Pvt. Ltd, Inc., Jr.) with a supporting quote. "
            f"If the text does not contain the answer, set found=false with empty strings.\n\n"
            f"Question: {question}\n\nDocument text:\n{text}",
            self._ASK_DOC_SCHEMA)
        if isinstance(result, dict) and "error" not in result:
            result["lines"] = lines_range
            # Cap evidence to keep root context small
            if len(result.get("evidence", "")) > 150:
                result["evidence"] = result["evidence"][:150] + "..."
            self._track_candidate(result)
        return result

    def _t_ask_search(self, file=None, query=None, question=None, max_snippets=3, **kwargs):
        """Search within a document, extract top matching paragraphs, ask sub-LM.

        Combines search() + snippet extraction + llm_query_structured() in one call.
        More targeted than ask_doc — only the matching paragraphs go to the sub-LM,
        not a fixed line range. Returns {"answer", "evidence", "lines"}.

        Accepts flexible kwargs: file/doc/docname/doc_id/path, query/terms/keyword, question/q.
        Also accepts a search_all result dict as the file argument.
        """
        # Resolve aliases
        file = file or self._extract_kwarg(kwargs, self._FILE_ALIASES)
        query = query or self._extract_kwarg(kwargs, self._QUERY_ALIASES)
        question = question or self._extract_kwarg(kwargs, self._QUESTION_ALIASES)
        if not file:
            return {"error": "ask_search requires a file path. Usage: ask_search(file, query, question)"}
        if not query:
            return {"error": "ask_search requires search terms. Usage: ask_search(file, query, question)"}
        if not question:
            return {"error": "ask_search requires a question. Usage: ask_search(file, query, question)"}
        file_str, err = self._resolve_file_arg(file)
        if err:
            return {"error": err}
        path, err = self._resolve_path(file_str)
        if err:
            return {"error": err}
        search_result = self._repl("search", path, "--query", query)
        if isinstance(search_result, dict) and "error" in search_result:
            return search_result
        matches = search_result.get("results", []) if isinstance(search_result, dict) else []
        if not matches:
            return {"answer": "", "evidence": "", "error": f"No matches for '{query}' in {Path(path).name}"}

        # Collect top matching paragraphs by reading around each match
        snippets = []
        for m in matches[:max_snippets]:
            line = m.get("line", 0)
            # Read a window around the match
            doc = self._repl("read", path, "--start", str(max(0, line - 2)), "--end", str(line + 20))
            if isinstance(doc, dict) and doc.get("text"):
                snippets.append(f"[lines {doc.get('range', '')}]\n{doc['text']}")

        if not snippets:
            return {"answer": "", "evidence": "", "error": "Could not read matching paragraphs"}

        combined = "\n\n---\n\n".join(snippets)
        # Cap to keep sub-LM prompt reasonable
        if len(combined) > 50000:
            combined = combined[:50000] + "\n...(truncated)"

        result = self._llm_query_structured(
            f"Answer this question based ONLY on the text snippets below. "
            f"Set found=true and extract the exact answer as it appears in the text "
            f"(preserve full names, titles, suffixes like Pvt. Ltd, Inc., Jr.) with a supporting quote. "
            f"If the text does not contain the answer, set found=false with empty strings.\n\n"
            f"Question: {question}\n\nText snippets:\n{combined}",
            self._ASK_DOC_SCHEMA)
        if isinstance(result, dict) and "error" not in result:
            # Include which lines matched
            match_lines = [str(m.get("line", "?")) for m in matches[:max_snippets]]
            result["lines"] = ",".join(match_lines)
            if len(result.get("evidence", "")) > 150:
                result["evidence"] = result["evidence"][:150] + "..."
            self._track_candidate(result)
        return result

    def _t_chunk(self, *files, sections=None, output_dir=None, max_chars=50000):
        resolved = []
        for f in files:
            path, err = self._resolve_path(f)
            if err:
                return {"error": err}
            resolved.append(path)
        files = resolved
        # Default output_dir to work_dir/chunks
        if output_dir:
            out_resolved = Path(output_dir).resolve()
            try:
                out_resolved.relative_to(self._work_dir)
            except ValueError:
                return {"error": f"Output path not allowed: {output_dir}"}
        args = ["chunk"] + [str(f) for f in files] + ["--max-chars", str(max_chars)]
        if sections is not None:
            args += ["--sections", ",".join(str(s) for s in sections)]
        if output_dir:
            args += ["--output-dir", str(output_dir)]
        return self._repl(*args)

    def _t_aggregate(self, findings_dir, output=None):
        path, err = self._resolve_path(findings_dir)
        if err:
            return {"error": err}
        args = ["aggregate", path]
        if output:
            out_resolved = Path(output).resolve()
            try:
                out_resolved.relative_to(self._work_dir)
            except ValueError:
                return {"error": f"Output path not allowed: {output}"}
            args += ["--output", str(out_resolved)]
        return self._repl(*args)

    # --- Sub-LM calls ---

    def _llm_query(self, prompt, model=None):
        """Plain LM call — maps to paper's llm_query()."""
        self._sub_calls += 1
        prompt_len = len(str(prompt))
        _dbg(f"llm_query called: {prompt_len} chars, model={model or self.sub_model}")
        if prompt_len > self.MAX_SUB_PROMPT_CHARS:
            return (f"Error: prompt too large ({prompt_len:,} chars, limit {self.MAX_SUB_PROMPT_CHARS:,}). "
                    f"Use search() or search_all() to find relevant docs first, then pass only the relevant text to llm_query.")
        start = time.time()
        try:
            resp, _, _ = claude_call(str(prompt), model=model or self.sub_model,
                                    timeout=600, disable_tools=True,
                                    effort=self.sub_effort)
            _dbg(f"llm_query done: {time.time()-start:.1f}s, response={len(resp)}chars")
            return resp
        except TimeoutError:
            _dbg(f"llm_query TIMEOUT after {time.time()-start:.1f}s")
            return f"Error: llm_query timed out (prompt was {len(str(prompt))} chars). Try splitting into smaller chunks via llm_query_batched."
        except RuntimeError as e:
            if "Usage Policy" in str(e) or "violate" in str(e):
                _dbg(f"llm_query CONTENT_FILTER after {time.time()-start:.1f}s")
                raise ContentFilterError(str(e)) from e
            _dbg(f"llm_query ERROR after {time.time()-start:.1f}s: {type(e).__name__}: {e}")
            return f"Error: {type(e).__name__}: {e}"
        except Exception as e:
            _dbg(f"llm_query ERROR after {time.time()-start:.1f}s: {type(e).__name__}: {e}")
            return f"Error: {type(e).__name__}: {e}"

    def _llm_query_structured(self, prompt, schema, model=None):
        """LM call with guaranteed structured output via --json-schema.

        Args:
            prompt: The extraction prompt.
            schema: JSON Schema dict defining the output structure.
        Returns:
            Parsed dict/list matching the schema.
        """
        self._sub_calls += 1
        prompt_len = len(str(prompt))
        if prompt_len > self.MAX_SUB_PROMPT_CHARS:
            return {"error": f"prompt too large ({prompt_len:,} chars, limit {self.MAX_SUB_PROMPT_CHARS:,})"}
        try:
            resp, _, _ = claude_call(str(prompt), model=model or self.sub_model,
                                    json_schema=schema, timeout=600, disable_tools=True,
                                    effort=self.sub_effort)
            return resp
        except TimeoutError:
            return {"error": f"llm_query_structured timed out (prompt was {len(str(prompt))} chars)"}
        except Exception as e:
            return {"error": f"{type(e).__name__}: {e}"}

    def _llm_query_batched(self, prompts, model=None):
        """Parallel plain LM calls — maps to paper's llm_query_batched()."""
        if not prompts:
            return []
        # Pre-check prompts against size cap — mark oversized ones, run the rest
        model = model or self.sub_model
        results = [""] * len(prompts)
        safe_prompts = {}  # index -> prompt (only prompts under the cap)
        for i, p in enumerate(prompts):
            p_len = len(str(p))
            if p_len > self.MAX_SUB_PROMPT_CHARS:
                results[i] = (f"Error: prompt[{i}] too large ({p_len:,} chars, limit {self.MAX_SUB_PROMPT_CHARS:,}). "
                              f"Split into smaller chunks.")
            else:
                safe_prompts[i] = p
        if not safe_prompts:
            return results
        def _sub_call(p):
            return claude_call(str(p), model=model, disable_tools=True,
                               effort=self.sub_effort)
        with ThreadPoolExecutor(max_workers=min(4, len(safe_prompts))) as pool:
            futures = {pool.submit(_sub_call, p): i
                       for i, p in safe_prompts.items()}
            for fut in as_completed(futures):
                idx = futures[fut]
                try:
                    resp, _, _ = fut.result()
                    results[idx] = resp
                except RuntimeError as e:
                    if "Usage Policy" in str(e) or "violate" in str(e):
                        raise ContentFilterError(str(e)) from e
                    results[idx] = f"Error: {e}"
                except Exception as e:
                    results[idx] = f"Error: {e}"
        return results

    def _rlm_query(self, prompt, context=None, model=None):
        """Recursive child RLM — maps to paper's rlm_query().

        Args:
            prompt: The question/task for the child RLM.
            context: Optional separate context text. If provided, written to a temp file.
                     If None, child inherits parent's context_dir files.
            model: Optional model override.

        Depth semantics match upstream (rlm/core/rlm.py:667):
        next_depth = depth + 1. If next_depth >= max_depth, fall back to plain LM call.
        """
        next_depth = self.depth + 1
        if next_depth >= self.max_depth:
            return self._llm_query(prompt, model)

        # If context provided, write to temp file so child can navigate it.
        # If not, child inherits parent's files (excluding scratch files from prior children).
        if context is not None:
            ctx_file = self._work_dir / f"_child_context_{next_depth}.txt"
            ctx_file.write_text(str(context), encoding="utf-8")
            child_files = [str(ctx_file)]
        else:
            child_files = [str(p) for p in sorted(self._work_dir.glob("*.txt"))
                           if not p.name.startswith("_child_context_")]

        child = RLMRunner(
            model=model or self.model,
            sub_model=self.sub_model,
            root_effort=self.root_effort,
            sub_effort=self.sub_effort,
            max_iterations=self.max_iterations,
            max_depth=self.max_depth,
            depth=next_depth,
            verbose=self.verbose,
        )
        try:
            return child.completion(None, str(prompt), context_files=child_files)
        except Exception as e:
            return f"Error: child RLM failed - {e}"

    def _rlm_query_batched(self, prompts, contexts=None, model=None):
        """Parallel recursive child RLMs — maps to upstream rlm_query_batched().

        Args:
            prompts: List of questions/tasks.
            contexts: Optional list of context texts (same length as prompts).
                      If None, each prompt is used as its own context.
            model: Optional model override.

        Falls back to llm_query_batched if at max depth.
        """
        if not prompts:
            return []
        next_depth = self.depth + 1
        if next_depth >= self.max_depth:
            return self._llm_query_batched(prompts, model)

        results = [""] * len(prompts)

        def _run_child(idx, prompt):
            ctx = contexts[idx] if contexts and idx < len(contexts) else None
            if ctx is not None:
                ctx_file = self._work_dir / f"_child_context_{next_depth}_{idx}.txt"
                ctx_file.write_text(str(ctx), encoding="utf-8")
                child_files = [str(ctx_file)]
            else:
                child_files = [str(p) for p in sorted(self._work_dir.glob("*.txt"))
                               if not p.name.startswith("_child_context_")]

            child = RLMRunner(
                model=model or self.model,
                sub_model=self.sub_model,
                root_effort=self.root_effort,
                sub_effort=self.sub_effort,
                max_iterations=self.max_iterations,
                max_depth=self.max_depth,
                depth=next_depth,
                verbose=self.verbose,
            )
            try:
                results[idx] = child.completion(None, str(prompt), context_files=child_files)
            except Exception as e:
                results[idx] = f"Error: child RLM failed - {e}"

        with ThreadPoolExecutor(max_workers=min(4, len(prompts))) as pool:
            futures = [pool.submit(_run_child, i, p) for i, p in enumerate(prompts)]
            for fut in as_completed(futures):
                fut.result()  # re-raise unexpected errors
        return results

    # --- Signals ---

    def _check_final_in_text(self, text):
        """Check for FINAL_VAR or FINAL in plain text. FINAL_VAR first (upstream order).
        Returns the answer string, or None."""
        var_name = find_final_var_text(text)
        if var_name is not None:
            result = self._final_var(var_name)
            if self._final_answer is not None:
                return self._final_answer
            # Variable not found — don't treat as final (upstream behavior)
            return None
        final = find_final_text(text)
        if final is not None:
            return final
        return None

    def _final(self, answer):
        self._final_answer = str(answer)
        return self._final_answer

    def _final_var(self, variable_name):
        """Return a REPL variable's value as the final answer.

        Matches upstream (rlm/environments/local_repl.py:215).
        Accepts a string variable name or a direct value.
        """
        if not isinstance(variable_name, str):
            self._final_answer = str(variable_name)
            return self._final_answer
        variable_name = variable_name.strip().strip("\"'")
        skip = {"__builtins__", "__name__"}
        if variable_name in self._namespace and variable_name not in skip:
            self._final_answer = str(self._namespace[variable_name])
            return self._final_answer
        available = [k for k in self._namespace if not k.startswith("_")
                     and k not in skip and not callable(self._namespace[k])]
        return f"Error: Variable '{variable_name}' not found. Available: {available}"

    def _show_vars(self):
        skip = {"__builtins__", "__name__"}
        return {k: type(v).__name__ for k, v in self._namespace.items()
                if k not in skip and not callable(v)}

    def _should_compact(self):
        """Return True if context has reached the compaction threshold."""
        last_ctx = self.root_usage.get("input_tokens", 0)
        return last_ctx >= self._compaction_threshold

    def _should_bail(self, next_msg_chars=0):
        """Return True if context is at the hard limit — force FINAL, don't compact."""
        last_ctx = self.root_usage.get("input_tokens", 0)
        estimated_next = last_ctx + (next_msg_chars // 4)
        return estimated_next >= self._hard_context_limit

    def _compact(self, question):
        """Summarize progress, reset session, continue with fresh context.

        The REPL namespace survives — only the server-side conversation history is reset.
        Matches upstream _compact_history (rlm/core/rlm.py:546).
        """
        self._compaction_count += 1
        self._log(f"Compaction #{self._compaction_count} at {self.root_usage.get('input_tokens', 0):,} tokens")

        # Ask model to summarize on the current (full) session
        summary, _, usage = claude_call(
            "Summarize your progress so far. Include:\n"
            "1. Which sub-questions you have answered and which remain.\n"
            "2. Any concrete intermediate results (names, dates, doc filenames, variable names) — preserve these exactly.\n"
            "3. What your next search action should be.\n"
            "Be concise (1-3 paragraphs) but preserve all key results.",
            model=self.model, session_id=self.session_id,
            effort=self.root_effort, timeout=self.root_timeout)
        self._track_root_usage(usage)

        # Store full summary in REPL namespace so model can reference it
        if "history" not in self._namespace:
            self._namespace["history"] = []
        self._namespace["history"].append(summary)

        # Reset session — next claude_call starts fresh
        self.session_id = None
        self.root_usage["input_tokens"] = 0

        self._log(f"Compaction done. Summary: {summary[:300]}")

    def _track_root_usage(self, usage):
        """Track cumulative Root LM token usage."""
        if not usage:
            return
        # input_tokens only counts non-cached tokens. Full context =
        # input_tokens + cache_read + cache_creation (SDK caches aggressively)
        in_tok = usage.get("input_tokens", 0)
        cache_read = usage.get("cache_read_input_tokens", 0)
        cache_create = usage.get("cache_creation_input_tokens", 0)
        out_tok = usage.get("output_tokens", 0)
        total_in = in_tok + cache_read + cache_create

        self.root_usage["input_tokens"] = total_in  # latest call's full context
        self.root_usage["output_tokens"] += out_tok
        self.root_usage["calls"] += 1
        if total_in > self._peak_context_tokens:
            self._peak_context_tokens = total_in
        self._log(f"Root LM context: {total_in:,} in ({in_tok} new + {cache_read} cached + "
                  f"{cache_create} cache_create) + {out_tok} out "
                  f"(call #{self.root_usage['calls']})")

    def get_trace(self):
        """Return a trace dict for post-hoc inspection."""
        # Check if convergence would have fired
        convergence_fired = False
        if len(self._candidate_answers) >= 2:
            from collections import Counter
            convergence_fired = any(
                c >= 2 for c in Counter(n for n, *_ in self._candidate_answers).values()
            )
        return {
            "root_calls": self.root_usage.get("calls", 0),
            "root_peak_context_tokens": self._peak_context_tokens,
            "root_last_context_tokens": self.root_usage.get("input_tokens", 0),
            "root_total_output_tokens": self.root_usage.get("output_tokens", 0),
            "sub_calls": self._sub_calls,
            "iterations_used": self.iterations_used,
            "extractions": self._extraction_log,
            "candidates": [(n, o, l, it) for n, o, l, it in self._candidate_answers],
            "convergence_fired": convergence_fired,
            "extraction_fallback_fired": self._extraction_fallback_fired,
            "compaction_count": self._compaction_count,
        }

    def _log(self, msg):
        if self.verbose:
            prefix = "  " * self.depth
            print(f"{prefix}[RLM d={self.depth}] {msg}", file=sys.stderr)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def cmd_run(args):
    files = [Path(f) for f in args.files]
    for f in files:
        if not f.exists():
            print(f"File not found: {f}", file=sys.stderr)
            sys.exit(1)

    runner = RLMRunner(
        model=args.model, sub_model=args.sub_model,
        root_effort=args.root_effort, sub_effort=args.sub_effort,
        max_iterations=args.max_iterations, max_depth=args.max_depth,
        verbose=not args.quiet,
    )

    start = time.perf_counter()
    answer = runner.completion(None, args.question, [str(f) for f in files])
    elapsed = time.perf_counter() - start

    if args.output:
        result = {
            "question": args.question, "answer": answer,
            "files": [str(f) for f in files],
            "iterations": runner.iterations_used, "elapsed": round(elapsed, 1),
            "trajectory": runner._trajectory,
        }
        Path(args.output).write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"Written to {args.output}", file=sys.stderr)

    print(answer)


def main():
    parser = argparse.ArgumentParser(description="RLM Runner — Claude Code Max subscription")
    sub = parser.add_subparsers(dest="command")

    sp = sub.add_parser("run", help="Run RLM to answer a question about text files")
    sp.add_argument("-q", "--question", required=True)
    sp.add_argument("-f", "--files", nargs="+", required=True)
    sp.add_argument("--model", default="sonnet", help="Root model (default: sonnet)")
    sp.add_argument("--sub-model", default="haiku", help="Sub-call model (default: haiku)")
    sp.add_argument("--root-effort", default=None, choices=["low", "medium", "high", "max"],
                    help="Reasoning effort for root LM (default: SDK default)")
    sp.add_argument("--sub-effort", default=None, choices=["low", "medium", "high", "max"],
                    help="Reasoning effort for sub-LMs (default: SDK default)")
    sp.add_argument("--max-iterations", type=int, default=30)
    sp.add_argument("--max-depth", type=int, default=2)
    sp.add_argument("-o", "--output", help="Write result JSON to file")
    sp.add_argument("--quiet", action="store_true")

    args = parser.parse_args()
    if not args.command:
        parser.print_help()
        return

    {"run": cmd_run}[args.command](args)


if __name__ == "__main__":
    main()
