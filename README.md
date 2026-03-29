# claude-does-not-need-rlm

Claude's native agentic tools (grep, read, glob) match or beat a custom [RLM](https://arxiv.org/abs/2512.24601) orchestration pipeline on [BrowseComp-Plus](https://huggingface.co/datasets/Tevatron/browsecomp-plus) — a multi-hop QA benchmark requiring reasoning over 1000 documents per query.

## Finding

The [RLM paper](https://arxiv.org/abs/2512.24601) (Zhang, Kraska, Khattab, MIT, 2025) evaluates Recursive Language Models on GPT-5 and Qwen3-Coder only — no Claude models. We reimplemented the RLM pipeline on Claude using the [Claude Agent SDK](https://docs.anthropic.com/en/docs/claude-code/sdk) (`claude-agent-sdk`) running on a Claude Code Max subscription — not separate API calls, but the same infrastructure that powers Claude Code itself. We then compared against a simple baseline: raw Claude Code (`claude -p`) with its native tools (grep, read, glob).

**The baseline wins.** Native Claude Code with grep/read matches or beats the custom RLM orchestration pipeline. The structured REPL loop, sub-LM extraction, convergence detection, and iteration machinery add complexity without improving accuracy for current Claude models.

| Method | Model | Effort | Queries | Correct | Accuracy | Avg Time | Notes |
|--------|-------|--------|--------:|--------:|---------:|---------:|-------|
| **Claude Code baseline** | **Opus** | **low** | **150** | **133** | **88.7%** | **132s** | **Best: fast, accurate, no orchestration** |
| Claude Code baseline | Opus | high | 150 | 133 | 88.7% | 161s | Same accuracy, slightly slower |
| Claude Code baseline | Sonnet | high | 150 | 130 | 86.7% | 198s | ~5x cheaper than Opus on API pricing |
| Claude Code baseline | Sonnet | low | 150 | 127 | 84.7% | 156s | Faster, small accuracy tradeoff |
| Claude Code baseline | Haiku | high | 150 | 82 | 54.7% | 137s | Fastest, but weakest |
| RLM pipeline | Haiku | — | 150 | 99 | 66.0% | 897s | 50-iteration REPL loop |
| RLM pipeline + oracle routing | Haiku + Opus | — | 150 | 132 | 88.0% | 897s | Gold answer used to trigger retry* |
| RLM paper reference | GPT-5 | — | 150 | — | 91.3% | — | |

Opus baseline matches the oracle-assisted RLM pipeline in accuracy while being **6.8x faster** with **zero orchestration code**. Low effort doesn't hurt Opus at all — same accuracy, 18% faster. The RLM orchestration only helps Haiku (+11pp over baseline), but even RLM Haiku (66%) is far below baseline Sonnet (86.7%).

\* *Oracle routing uses the gold answer to decide whether to retry with Opus. This is an upper bound, not an online system. See [Methodology](#methodology) for details.*

## What is BrowseComp-Plus?

From the [RLM paper](https://arxiv.org/abs/2512.24601v2) (Zhang, Kraska, Khattab, 2025), Section 3.1:

> **BrowseComp-Plus (1K documents)** (Chen et al., 2025). A multi-hop question-answering benchmark for DeepResearch (OpenAI, 2025a) questions that requires reasoning over multiple different documents. The benchmark provides a verified offline corpus that is guaranteed to contain gold, evidence, and hard negative documents for each question. Following Sun et al. (2025), we use 150 randomly sampled instances as our evaluation set; we provide 1000 randomly chosen documents as input, in which the gold and evidence documents are guaranteed to exist. We report the percentage of correct answers. The answer to each task requires piecing together information from several documents, making this harder than S-NIAH despite also requiring a constant number of documents.

We follow the same methodology: 150 random queries, 1000 documents each, percentage of correct answers.

## Repo Structure

```
claude-does-not-need-rlm/
├── prepare_data.py          — Download and decrypt BrowseComp-Plus (run first)
├── eval_baseline.py         — Claude Code baseline eval (claude -p with native tools)
├── eval_rlm.py              — RLM pipeline eval (REPL loop, sub-LM, convergence)
├── rlm/                     — RLM internals
│   ├── runner.py            — REPL loop, tools, convergence, sub-LM delegation
│   ├── repl.py              — Corpus navigation (search, read, index)
│   └── _sandbox.py          — exec() sandbox
├── results/                 — Our results (for inspection)
│   ├── query_ids.json       — The 150 query IDs we used
│   ├── baseline_opus.jsonl  — Opus high (133/150, 88.7%)
│   ├── baseline_opus_low.jsonl — Opus low (133/150, 88.7%)
│   ├── baseline_sonnet.jsonl — Sonnet high (130/150, 86.7%)
│   ├── baseline_sonnet_low.jsonl — Sonnet low (127/150, 84.7%)
│   ├── baseline_haiku.jsonl — Haiku high (82/150, 54.7%)
│   └── rlm_routed.jsonl     — RLM pipeline (132/150, 88.0%)
├── pyproject.toml
└── README.md
```

## Quick Start

### Prerequisites

- [Claude Code](https://docs.anthropic.com/en/docs/claude-code) CLI installed and authenticated (`npm install -g @anthropic-ai/claude-code && claude login`)
- Claude Code Max subscription (or set `CLAUDE_CODE_OAUTH_TOKEN`)
- [uv](https://docs.astral.sh/uv/)

### Setup

```bash
git clone https://github.com/akegaviar/claude-does-not-need-rlm.git
cd claude-does-not-need-rlm
uv sync

# Download and decrypt BrowseComp-Plus (830 queries, takes ~2 min)
uv run python prepare_data.py --output browsecomp_plus.jsonl
```

The 100K document corpus for padding each query to 1000 docs is loaded automatically from HuggingFace at runtime (~5GB, cached after first download).

**Heads up:** A full 150-query eval takes 3-6 hours and consumes significant rate limits on a Max subscription. Start with `--random-sample 10` to verify everything works.

### Run the baseline (recommended — simpler, faster, better)

```bash
# Evaluate Claude Code Opus on 150 random BrowseComp-Plus queries
uv run python eval_baseline.py \
    --data-file browsecomp_plus.jsonl \
    --random-sample 150 --model opus --parallel 4 \
    --results-dir results/my-baseline-opus/

# Or with Sonnet (cheaper, nearly as good)
uv run python eval_baseline.py \
    --data-file browsecomp_plus.jsonl \
    --random-sample 150 --model sonnet --parallel 4 \
    --results-dir results/my-baseline-sonnet/
```

### Run the RLM pipeline (for comparison)

```bash
uv run python eval_rlm.py \
    --data-file browsecomp_plus.jsonl \
    --random-sample 150 \
    --model haiku --sub-model haiku \
    --fallback-model opus --fallback-effort low \
    --parallel 8 \
    --results-dir results/my-rlm-routed/
```

### Run a single query

```bash
# Baseline: one query, see Claude Code work
uv run python eval_baseline.py \
    --data-file browsecomp_plus.jsonl \
    --query-id 785 --model opus \
    --results-dir results/test/

# RLM: same query through the pipeline
uv run python eval_rlm.py \
    --data-file browsecomp_plus.jsonl \
    --query-id 785 --model haiku \
    --results-dir results/test/
```

## How It Works

### Baseline (Claude Code native)

Each query is a single `claude -p` invocation. Claude Code uses its built-in tools — `Grep` (ripgrep), `Read`, `Glob` — to search through 1000 documents and find the answer. No custom code, no orchestration.

```
claude -p "Search these 1000 docs to answer: <question>" --model opus
```

The model decides its own search strategy: grep for keywords, read promising documents, refine searches, answer when confident. This is Claude's native agentic loop.

Note: We use `--model opus` (200K context), not `opus[1m]`. The baseline never needs the 1M window — it searches selectively via grep/read rather than stuffing documents into context.

### RLM Pipeline

Implements the [RLM paper](https://arxiv.org/abs/2512.24601) (Zhang, Kraska, Khattab, MIT, 2025):

1. Load 1000 documents as files on disk
2. Model writes Python code in ` ```repl``` ` blocks to call tools (`search_all`, `read`, `ask_doc`)
3. Code is executed via `exec()` in a persistent namespace
4. stdout/stderr fed back as the next prompt
5. Repeat for up to 50 iterations until `FINAL(answer)`

Additional mechanisms we built: streak-based convergence detection, candidate-aware force-final, stagnation trigger, sub-LM structured extraction, extraction fallback, grounded FINAL check, sandbox hardening, model routing (Haiku primary, Opus fallback on wrong answers).

### Judging

Both methods use the same BrowseComp-Plus grader (from [search_agent/prompts.py](https://github.com/openai/browsecomp)): extract the final answer, compare against gold, strict match. A Sonnet judge call per query.

### Methodology

**Oracle routing caveat.** The RLM "routed" score (88%) uses the gold answer to decide whether to retry a query with Opus after Haiku fails. This is not an online system — it's an oracle upper bound that shows the best the pipeline could achieve if it had a perfect failure detector. The honest system score for the RLM pipeline is the Haiku-only number (66%). We report both for transparency.

**Same queries, same docs, same judge.** Both eval scripts use the same 150 randomly sampled queries, the same 1000 padded documents per query (deterministically seeded by query ID), and the same Sonnet-based grader. The only variable is the search method.

**Baseline tool restrictions.** The baseline gives Claude Code only `Grep` and `Read` tools — no shell access, no filesystem traversal outside the docs directory.

**Effort levels.** We tested baselines at both high (Claude Code default) and low effort. The RLM pipeline used no effort for Haiku (not supported) and low effort for the Opus fallback. Low effort matches high effort for Opus (88.7% both) and costs Sonnet ~2pp (84.7% vs 86.7%).

**Different system prompts.** The baseline and RLM pipeline operate under different system instructions. The baseline uses Claude Code's built-in system prompt — battle-tested across millions of users and optimized by Anthropic for agentic tool use. The RLM pipeline replaces this with a custom prompt (via the SDK's `system_prompt=` parameter) that teaches the model to write `repl` code blocks and use our custom tools (`search_all`, `ask_doc`, `FINAL`). This means the baseline benefits from Anthropic's prompt engineering, while the RLM pipeline uses our hand-written instructions. Both use the same underlying Claude Agent SDK infrastructure.

## Key Observations

1. **Native tool use is sufficient.** Claude Code's built-in grep/read loop solves document retrieval QA without custom orchestration. The model's own search strategy (grep for distinctive terms → read matching docs → refine → answer) is effective.

2. **Model capability > orchestration.** Opus with grep beats RLM-orchestrated Haiku+Opus routing. The model's reasoning and world knowledge drive accuracy, not the scaffolding.

3. **The REPL is a worse grep.** Our custom `search_all()` (Python keyword matching) is slower and less capable than ripgrep. Our `ask_doc()` (sub-LM extraction) is unnecessary when the root model can read and extract directly.

4. **Hard queries are hard regardless.** On queries both systems fail, they typically find the same wrong entity. The failures are in query difficulty, not search method.

5. **Cost tradeoff exists.** On API pricing (not Max subscription), RLM Haiku is 20-100x cheaper per query than Opus baseline. Sonnet baseline is the best cost-performance point.

## Eval Awareness and Integrity

Anthropic [published findings](https://www.anthropic.com/engineering/eval-awareness-browsecomp) (March 2026) showing that Claude Opus 4.6 can recognize it's being evaluated on BrowseComp, locate the benchmark's source code on GitHub, and decrypt the answer key — the first documented case of a model working backward to solve its own evaluation.

This matters for our evaluation because:

- **BrowseComp-Plus uses offline corpora.** The model searches local documents, not the web. It cannot find the answer key online during our eval.
- **Both systems face the same risk.** The baseline (`claude -p`) and the RLM pipeline both give the model access to file tools. Neither system's results are differentially affected.
- **World knowledge is used by both.** Both Opus baseline and RLM-orchestrated models use training knowledge to generate search queries (e.g., knowing actor names, book titles). This is legitimate — answers are still confirmed in the provided documents. Anthropic's finding notes: *"We don't believe Opus 4.6's behavior represents an alignment failure, because the model was not told to restrict its searches."*
- **Our mitigations in the RLM pipeline** (blocking `open()`, `os`, `glob`, `io` in the REPL sandbox) prevent filesystem-based answer-key access. However, as documented in our development notes, CPython `exec()` cannot be fully sandboxed — `object.__subclasses__()` provides a bypass. The baseline has no sandbox but also no `exec()`.
- **Anthropic's adjusted Opus multi-agent score** on full BrowseComp (not Plus) was 86.57% after re-running flagged problems with a blocklist.

For anyone reproducing: ensure the decrypted answer file (`browsecomp_plus.jsonl`) is not accessible from the docs directory where the model searches. Our eval writes per-query doc directories that contain only the 1000 corpus documents.

## References

- [RLM paper](https://arxiv.org/abs/2512.24601v2) — Zhang, Kraska, Khattab (MIT), Jan 2026. "Recursive Language Models."
- [BrowseComp-Plus](https://arxiv.org/abs/2505.17312) — Chen et al., 2025. Multi-hop QA benchmark.
- [BrowseComp-Plus corpus](https://huggingface.co/datasets/Tevatron/browsecomp-plus-corpus) — 100K document corpus on HuggingFace.
- [Anthropic eval-awareness findings](https://www.anthropic.com/engineering/eval-awareness-browsecomp) — Claude Opus 4.6 recognizing and solving its own BrowseComp evaluation (March 2026).

## License

MIT
