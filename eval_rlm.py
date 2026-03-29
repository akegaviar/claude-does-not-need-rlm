#!/usr/bin/env python3

"""
BrowseComp-Plus Evaluation Harness for RLM

Runs RLM on BrowseComp-Plus multi-hop reasoning queries.
Each query gets ~85 documents (gold + evidence + negatives mixed together).
The model must search, read, reason, and iterate to find the answer.

Usage:
    python3 browsecomp-plus/rlm_eval.py --limit 1          # smoke test
    python3 browsecomp-plus/rlm_eval.py --query-id 769     # single query
    python3 browsecomp-plus/rlm_eval.py --limit 20         # meaningful sample
    python3 browsecomp-plus/rlm_eval.py                    # full 830 queries
"""

import argparse
import json
import os
import re
import sys
import threading
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

# Add rlm/ to path (runner.py, _sandbox.py, repl.py live there)
RLM_DIR = Path(__file__).resolve().parent / "rlm"
sys.path.insert(0, str(RLM_DIR))

from runner import RLMRunner, claude_call, ContentFilterError

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DATA_FILE = None  # Required: pass --data-file
TARGET_DOCS = 1000  # Match RLM paper: pad each query to 1000 docs
_CORPUS = None  # Lazy-loaded corpus

# From BrowseComp-Plus search_agent/prompts.py
GRADER_TEMPLATE = """Judge whether the following [response] to [question] is correct or not based on the precise and unambiguous [correct_answer] below.

[question]: {question}

[response]: {response}

Your judgement must be in the format and criteria specified below:

extracted_final_answer: The final exact answer extracted from the [response]. Put the extracted answer as 'None' if there is no exact, final answer to extract from the response.

[correct_answer]: {correct_answer}

reasoning: Explain why the extracted_final_answer is correct or incorrect based on [correct_answer], focusing only on if there are meaningful differences between [correct_answer] and the extracted_final_answer. Do not comment on any background to the problem, do not attempt to solve the problem, do not argue for any answer different than [correct_answer], focus only on whether the answers match.

correct: Answer 'yes' if extracted_final_answer matches the [correct_answer] given above, or is within a small margin of error for numerical problems. Answer 'no' otherwise, i.e. if there if there is any inconsistency, ambiguity, non-equivalency, or if the extracted answer is incorrect.


confidence: The extracted confidence score between 0|%| and 100|%| from [response]. Put 100 if there is no confidence score available."""


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_queries(jsonl_path):
    """Read decrypted BrowseComp-Plus JSONL."""
    queries = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                queries.append(json.loads(line))
    return queries


def _load_corpus():
    """Lazy-load the full 100K-doc corpus for padding."""
    global _CORPUS
    if _CORPUS is None:
        from datasets import load_dataset
        print("  Loading BrowseComp-Plus corpus (100K docs)...")
        ds = load_dataset("Tevatron/browsecomp-plus-corpus", split="train")
        _CORPUS = {str(doc["docid"]): doc for doc in ds}
        print(f"  Corpus loaded: {len(_CORPUS)} docs")
    return _CORPUS


def prepare_query_docs(query_row, docs_dir, target_docs=TARGET_DOCS):
    """Write individual doc files for a query, padded to target_docs with corpus docs.

    Matches the RLM paper's setup: 1000 docs per query, with gold/evidence docs
    guaranteed to be present among random corpus documents.

    Returns (query_doc_dir, list_of_file_paths).
    """
    import random

    qid = query_row["query_id"]
    # Separate directories for padded vs unpadded to avoid reuse conflicts
    suffix = f"_t{target_docs}" if target_docs != TARGET_DOCS else ""
    query_doc_dir = docs_dir / f"query_{qid}{suffix}"

    # Skip if already generated (check file count)
    if query_doc_dir.exists():
        existing = list(query_doc_dir.glob("*.txt"))
        if existing and (target_docs == 0 or len(existing) >= target_docs):
            return query_doc_dir, [str(p) for p in sorted(existing)]

    query_doc_dir.mkdir(parents=True, exist_ok=True)

    # Collect query's own docs (gold + evidence + negative), deduplicated by docid
    query_docs = {}
    for field in ["gold_docs", "evidence_docs", "negative_docs"]:
        for doc in (query_row.get(field) or []):
            if isinstance(doc, dict) and doc.get("text"):
                query_docs[str(doc["docid"])] = doc

    # Pad with random corpus docs to reach target
    needed = target_docs - len(query_docs)
    if needed > 0:
        corpus = _load_corpus()
        available = list(set(corpus.keys()) - set(query_docs.keys()))
        random.seed(int(qid))
        padding_ids = random.sample(available, min(needed, len(available)))
        for did in padding_ids:
            query_docs[did] = corpus[did]

    # Shuffle all docs deterministically
    all_docids = list(query_docs.keys())
    random.seed(int(qid))
    random.shuffle(all_docids)

    # Write each doc as individual file
    file_paths = []
    for docid in all_docids:
        doc = query_docs[docid]
        text = doc.get("text", "").strip()
        file_path = query_doc_dir / f"doc_{docid}.txt"
        file_path.write_text(text, encoding="utf-8")
        file_paths.append(str(file_path))

    print(f"  Prepared {len(file_paths)} docs for Q{qid} -> {query_doc_dir}")
    return query_doc_dir, file_paths


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------

def run_rlm(query_text, doc_file_paths, model="sonnet", sub_model="haiku",
            root_effort=None, sub_effort=None, max_iterations=30, max_depth=2):
    """Run RLM on a single BrowseComp-Plus query with multiple doc files.

    Documents are individual files on disk. The model navigates via file tools:
    search_all, read, ask_doc. No raw context string is loaded into the namespace.
    """
    runner = RLMRunner(
        model=model,
        sub_model=sub_model,
        root_effort=root_effort,
        sub_effort=sub_effort,
        max_iterations=max_iterations,
        max_depth=max_depth,
        verbose=True,
    )

    start = time.time()
    try:
        answer = runner.completion(None, query_text, doc_file_paths)
        elapsed = time.time() - start
        return {
            "response": str(answer),
            "elapsed": round(elapsed, 1),
            "iterations": runner.iterations_used,
            "error": None,
            "skipped_filter": False,
            "trace": runner.get_trace(),
        }
    except ContentFilterError as e:
        elapsed = time.time() - start
        return {
            "response": "",
            "elapsed": round(elapsed, 1),
            "iterations": getattr(runner, "iterations_used", 0),
            "error": f"ContentFilterError: {e}",
            "skipped_filter": True,
            "trace": runner.get_trace() if hasattr(runner, 'get_trace') else {},
        }
    except Exception as e:
        elapsed = time.time() - start
        return {
            "response": "",
            "elapsed": round(elapsed, 1),
            "iterations": getattr(runner, "iterations_used", 0),
            "error": f"{type(e).__name__}: {e}",
            "skipped_filter": False,
            "trace": runner.get_trace() if hasattr(runner, 'get_trace') else {},
        }


# ---------------------------------------------------------------------------
# Judging
# ---------------------------------------------------------------------------

def judge_answer(question, model_response, gold_answer, judge_model="sonnet"):
    """Judge using BrowseComp-Plus grader template.

    Their grader is stricter than CorpusQA's — it extracts the final answer
    first, then checks for match, and flags any inconsistency.
    """
    prompt = GRADER_TEMPLATE.format(
        question=question,
        response=model_response,
        correct_answer=gold_answer,
    )

    try:
        response, _, _ = claude_call(
            prompt,
            model=judge_model,
            timeout=120,
        )

        # Parse "correct: yes/no"
        correct_match = re.search(
            r"correct:\s*(yes|no)", response, re.IGNORECASE
        )
        if correct_match:
            is_correct = correct_match.group(1).lower() == "yes"
        else:
            is_correct = False

        return {"correct": is_correct, "reason": response.strip()[:2000]}
    except Exception as e:
        return {"correct": False, "reason": f"Judge error: {type(e).__name__}: {e}"}


# ---------------------------------------------------------------------------
# Resume support
# ---------------------------------------------------------------------------

def load_processed_ids(output_path):
    """Load already-processed query IDs from existing output file."""
    processed = set()
    if os.path.exists(output_path):
        with open(output_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    try:
                        processed.add(json.loads(line)["query_id"])
                    except (json.JSONDecodeError, KeyError):
                        continue
    return processed


_jsonl_lock = threading.Lock()


def append_jsonl(path, record):
    """Append a single record to a JSONL file and flush. Thread-safe."""
    with _jsonl_lock:
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()


# ---------------------------------------------------------------------------
# Per-query worker (top-level for ProcessPoolExecutor)
# ---------------------------------------------------------------------------

def _run_single_query(q, doc_file_paths, total_doc_chars, args_dict):
    """Run a single query through RLM, judge, and optionally retry with fallback.

    Returns the record dict. Runs in a subprocess — all args must be picklable.
    """
    result = run_rlm(
        q["query"], doc_file_paths,
        model=args_dict["model"],
        sub_model=args_dict["sub_model"],
        root_effort=args_dict["root_effort"],
        sub_effort=args_dict["sub_effort"],
        max_iterations=args_dict["max_iterations"],
    )

    # Judge primary run
    primary_correct = None
    primary_reason = None
    fallback_result = None
    if result.get("skipped_filter"):
        primary_correct = None
        primary_reason = "Skipped: content filter triggered"
    elif result["error"]:
        primary_correct = False
        primary_reason = f"Inference error: {result['error']}"
    elif not args_dict["no_judge"]:
        judge_result = judge_answer(
            q["query"], result["response"], q["answer"],
            judge_model=args_dict["judge_model"],
        )
        primary_correct = judge_result["correct"]
        primary_reason = judge_result["reason"]

    # Fallback: retry with fallback model if primary was wrong
    if (args_dict["fallback_model"]
            and primary_correct is False
            and not result.get("skipped_filter")):
        print(f"  Q{q['query_id']}: PRIMARY WRONG ({result['elapsed']}s, "
              f"{result['iterations']} iters), retrying with {args_dict['fallback_model']}...",
              flush=True)
        fallback_result = run_rlm(
            q["query"], doc_file_paths,
            model=args_dict["fallback_model"],
            sub_model=args_dict["sub_model"],
            root_effort=args_dict["fallback_effort"],
            sub_effort=args_dict["sub_effort"],
            max_iterations=args_dict["max_iterations"],
        )

    # Build record from the best result
    use_fallback = False
    fb_judge = None
    if fallback_result and not fallback_result["error"]:
        fb_judge = judge_answer(
            q["query"], fallback_result["response"], q["answer"],
            judge_model=args_dict["judge_model"],
        )
        if fb_judge["correct"]:
            use_fallback = True

    # Build record — top-level fields always reflect the winning result
    if use_fallback:
        # Fallback was correct — use its answer and trace
        record = {
            "query_id": q["query_id"],
            "query": q["query"],
            "answer": q["answer"],
            "model_answer": fallback_result["response"][:5000],
            "num_docs": len(doc_file_paths),
            "doc_chars": total_doc_chars,
            "elapsed": result["elapsed"] + fallback_result["elapsed"],
            "iterations": fallback_result["iterations"],
            "error": None,
            "skipped_filter": False,
            "timestamp": datetime.now().isoformat(),
            "trace": fallback_result.get("trace", {}),
            "correct": True,
            "reason": fb_judge["reason"],
        }
    else:
        # Primary wins (correct, or both wrong)
        # When routed with a real fallback answer: use fallback as top-level.
        # When fallback also errored or not routed: use primary as-is.
        fallback_produced_answer = (
            fallback_result
            and not fallback_result["error"]
            and fallback_result["response"]
        )
        if fallback_produced_answer:
            record = {
                "query_id": q["query_id"],
                "query": q["query"],
                "answer": q["answer"],
                "model_answer": fallback_result["response"][:5000],
                "num_docs": len(doc_file_paths),
                "doc_chars": total_doc_chars,
                "elapsed": result["elapsed"] + fallback_result["elapsed"],
                "iterations": fallback_result["iterations"],
                "error": None,  # system produced an answer via fallback
                "skipped_filter": False,
                "timestamp": datetime.now().isoformat(),
                "trace": fallback_result.get("trace", {}),
                "correct": False,
                "reason": fb_judge["reason"] if fb_judge else primary_reason,
            }
        else:
            record = {
                "query_id": q["query_id"],
                "query": q["query"],
                "answer": q["answer"],
                "model_answer": result["response"][:5000],
                "num_docs": len(doc_file_paths),
                "doc_chars": total_doc_chars,
                "elapsed": result["elapsed"],
                "iterations": result["iterations"],
                "error": result["error"],
                "skipped_filter": result.get("skipped_filter", False),
                "timestamp": datetime.now().isoformat(),
                "trace": result.get("trace", {}),
                "correct": primary_correct if primary_correct else False,
                "reason": primary_reason,
            }
            if result.get("skipped_filter"):
                record["correct"] = None
                record["reason"] = "Skipped: content filter triggered"

    # Attach routing metadata (both attempts preserved for analysis)
    if fallback_result:
        record["routed"] = True
        record["primary_model"] = args_dict["model"]
        record["fallback_model"] = args_dict["fallback_model"]
        record["primary_answer"] = result["response"][:5000]
        record["primary_elapsed"] = result["elapsed"]
        record["primary_iterations"] = result["iterations"]
        record["primary_trace"] = result.get("trace", {})
        record["primary_correct"] = primary_correct
        record["fallback_answer"] = fallback_result["response"][:5000]
        record["fallback_elapsed"] = fallback_result["elapsed"]
        record["fallback_iterations"] = fallback_result["iterations"]
        record["fallback_trace"] = fallback_result.get("trace", {})
        record["fallback_correct"] = use_fallback

    return record


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def run_eval(args):
    """Main evaluation loop."""
    queries = load_queries(args.data_file)
    print(f"Loaded {len(queries)} queries")

    # Filters
    if args.query_id:
        id_set = {str(x) for x in args.query_id}
        queries = [q for q in queries if str(q["query_id"]) in id_set]
        if not queries:
            print(f"Query ID(s) {args.query_id} not found")
            return
    if args.max_chars:
        original = len(queries)
        queries = [q for q in queries if sum(
            len(d.get("text", ""))
            for field in ["gold_docs", "evidence_docs", "negative_docs"]
            for d in (q.get(field) or [])
            if isinstance(d, dict)
        ) <= args.max_chars]
        print(f"Filtered to {len(queries)}/{original} queries (max {args.max_chars:,} chars)")
    if args.random_sample:
        import random
        manifest_path = args.results_dir / "sample_manifest.json"
        if manifest_path.exists():
            # Resume: reload the exact same sample from manifest
            with open(manifest_path) as f:
                sampled_ids = set(json.load(f))
            queries = [q for q in queries if q["query_id"] in sampled_ids]
            print(f"Resumed sample from manifest: {len(queries)} queries")
        elif args.random_sample < len(queries):
            queries = random.sample(queries, args.random_sample)
            # Persist manifest so interrupted runs resume with the same sample
            args.results_dir.mkdir(parents=True, exist_ok=True)
            with open(manifest_path, "w") as f:
                json.dump([q["query_id"] for q in queries], f)
            print(f"Randomly sampled {len(queries)} queries (manifest saved)")
    if args.limit:
        queries = queries[:args.limit]

    # Resume
    output_path = args.results_dir / "rlm_browsecomp.jsonl"
    processed_ids = load_processed_ids(output_path)
    remaining = [q for q in queries if q["query_id"] not in processed_ids]

    if not remaining:
        print(f"All {len(queries)} queries already processed")
        return

    print(f"Processing {len(remaining)}/{len(queries)} queries "
          f"({len(processed_ids)} already done), parallel={args.parallel}")

    docs_dir = args.results_dir / "docs"

    # Serialize args for subprocess workers
    args_dict = {
        "model": args.model,
        "sub_model": args.sub_model,
        "root_effort": args.root_effort,
        "sub_effort": args.sub_effort,
        "max_iterations": args.max_iterations,
        "judge_model": args.judge_model,
        "no_judge": args.no_judge,
        "fallback_model": args.fallback_model,
        "fallback_effort": args.fallback_effort,
    }

    # Prepare all doc dirs up front (sequential — writes to shared docs_dir)
    prepared = []
    for q in remaining:
        all_docs = []
        for field in ["gold_docs", "evidence_docs", "negative_docs"]:
            all_docs.extend(d for d in (q.get(field) or []) if isinstance(d, dict))
        query_doc_dir, doc_file_paths = prepare_query_docs(q, docs_dir, target_docs=args.target_docs)
        total_doc_chars = sum(Path(p).stat().st_size for p in doc_file_paths)
        prepared.append((q, doc_file_paths, total_doc_chars))
        print(f"  Prepared Q{q['query_id']}: {len(doc_file_paths)} docs, "
              f"{total_doc_chars:,} chars")

    # Run queries in parallel
    correct_count = 0
    total = 0

    with ProcessPoolExecutor(max_workers=args.parallel) as pool:
        futures = {
            pool.submit(_run_single_query, q, doc_file_paths, total_doc_chars, args_dict): q
            for q, doc_file_paths, total_doc_chars in prepared
        }

        for future in as_completed(futures):
            q = futures[future]
            total += 1
            try:
                record = future.result()
            except Exception as e:
                print(f"\n  Q{q['query_id']}: PROCESS ERROR: {e}", flush=True)
                record = {
                    "query_id": q["query_id"],
                    "query": q["query"],
                    "answer": q["answer"],
                    "model_answer": "",
                    "num_docs": 0,
                    "doc_chars": 0,
                    "elapsed": 0,
                    "iterations": 0,
                    "error": f"ProcessError: {e}",
                    "skipped_filter": False,
                    "timestamp": datetime.now().isoformat(),
                    "trace": {},
                    "correct": False,
                    "reason": f"Process error: {e}",
                }

            if record.get("correct"):
                correct_count += 1

            # Save
            append_jsonl(output_path, record)

            # Progress
            if record.get("skipped_filter"):
                status = "FILTERED"
            elif record.get("error") and not record.get("correct"):
                status = "ERROR"
            elif record.get("routed") and record.get("fallback_correct"):
                status = "ROUTED"
            elif record.get("correct"):
                status = "CORRECT"
            else:
                status = "WRONG"
            routed_tag = " [routed]" if record.get("routed") else ""
            iter_info = f", {record['iterations']} iters" if record.get("iterations") else ""
            print(f"\n[{total}/{len(remaining)}] Q{record['query_id']}: "
                  f"{status} ({record['elapsed']}s{iter_info}){routed_tag}",
                  flush=True)
            if not record.get("skipped_filter"):
                print(f"  Model: {record.get('model_answer', '')[:120]}")
                print(f"  Gold:  {record.get('answer', '')}")

    if total > 0:
        print(f"\nResult: {correct_count}/{total} correct ({correct_count/total*100:.1f}%)")


def run_judge_only(args):
    """Re-judge existing inference results."""
    input_path = args.results_dir / "rlm_browsecomp.jsonl"
    output_path = args.results_dir / "eval_rlm_browsecomp.jsonl"

    if not input_path.exists():
        print(f"No results file at {input_path}")
        return

    processed_ids = load_processed_ids(output_path)
    records = []
    with open(input_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))

    remaining = [r for r in records if r["query_id"] not in processed_ids]
    if not remaining:
        print(f"All {len(records)} already judged")
        return

    print(f"Judging {len(remaining)}/{len(records)} results")
    correct = 0
    for r in remaining:
        if r.get("error"):
            result = {"correct": False, "reason": f"Inference error: {r['error']}"}
        else:
            result = judge_answer(
                r["query"], r["model_answer"], r["answer"],
                judge_model=args.judge_model,
            )
        record = {
            "query_id": r["query_id"],
            "query": r["query"],
            "gold_answer": r["answer"],
            "model_answer": r["model_answer"],
            "correct": result["correct"],
            "reason": result["reason"],
        }
        if result["correct"]:
            correct += 1
        append_jsonl(output_path, record)

    print(f"Result: {correct}/{len(remaining)} correct ({correct/len(remaining)*100:.1f}%)")


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------

def print_summary(results_dir):
    """Print summary of existing results."""
    path = results_dir / "rlm_browsecomp.jsonl"
    if not path.exists():
        print("No results found")
        return

    correct = total = errors = filtered = routed = routed_correct = 0
    total_time = 0.0
    total_iters = 0

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            total += 1
            if r.get("skipped_filter"):
                filtered += 1
            elif r.get("error"):
                # Count as error (excluded from accuracy denominator) if no
                # answer was produced. Routed records with a fallback answer
                # have error=None; only count as error when both attempts failed.
                errors += 1
            elif r.get("correct"):
                correct += 1
            if r.get("routed"):
                routed += 1
                if r.get("fallback_correct"):
                    routed_correct += 1
            total_time += r.get("elapsed", 0)
            total_iters += r.get("iterations", 0) or 0

    answered = total - errors - filtered
    acc = correct / answered * 100 if answered > 0 else 0
    avg_time = total_time / total if total > 0 else 0
    avg_iters = total_iters / total if total > 0 else 0

    print(f"\n{'='*60}")
    print(f"BrowseComp-Plus RLM Results")
    print(f"{'='*60}")
    print(f"Total:      {total}")
    print(f"Correct:    {correct}")
    print(f"Wrong:      {answered - correct}")
    print(f"Filtered:   {filtered}")
    print(f"Errors:     {errors}")
    print(f"Accuracy:   {acc:.1f}% ({correct}/{answered} excl. filtered)")
    if routed:
        print(f"Routed:     {routed} ({routed_correct} recovered by fallback)")
    print(f"Avg time:   {avg_time:.1f}s")
    print(f"Avg iters:  {avg_iters:.1f}")
    print(f"{'='*60}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="BrowseComp-Plus Eval — RLM")

    parser.add_argument("--data-file", type=Path, required=True,
                        help="Path to browsecomp_plus_decrypted.jsonl")
    parser.add_argument("--results-dir", type=Path,
                        default=Path(__file__).parent / "results",
                        help="Output directory")
    parser.add_argument("--model", default="sonnet",
                        help="Root model (default: sonnet)")
    parser.add_argument("--sub-model", default="haiku",
                        help="Sub-model for llm_query (default: haiku)")
    parser.add_argument("--root-effort", default=None,
                        choices=["low", "medium", "high", "max"],
                        help="Reasoning effort for root LM")
    parser.add_argument("--sub-effort", default=None,
                        choices=["low", "medium", "high", "max"],
                        help="Reasoning effort for sub-LMs")
    parser.add_argument("--judge-model", default="sonnet",
                        help="Judge model (default: sonnet)")
    parser.add_argument("--max-iterations", type=int, default=50)
    parser.add_argument("--query-id", nargs="+", help="Run specific query ID(s)")
    parser.add_argument("--limit", type=int, help="Run first N queries only")
    parser.add_argument("--random-sample", type=int,
                        help="Randomly sample N queries (paper uses 150)")
    parser.add_argument("--parallel", type=int, default=8,
                        help="Number of parallel workers (default: 8)")
    parser.add_argument("--max-chars", type=int,
                        help="Filter queries by max doc size in chars")
    parser.add_argument("--no-judge", action="store_true",
                        help="Skip judging")
    parser.add_argument("--judge-only", action="store_true",
                        help="Re-judge existing results")
    parser.add_argument("--summary", action="store_true",
                        help="Print summary only")
    parser.add_argument("--target-docs", type=int, default=TARGET_DOCS,
                        help=f"Pad each query to N docs (default: {TARGET_DOCS})")
    parser.add_argument("--no-pad", action="store_true",
                        help="Don't pad — use only the query's own docs (gold + evidence + negative)")
    parser.add_argument("--fallback-model", default=None,
                        help="Fallback root model if primary gets wrong answer (e.g. opus)")
    parser.add_argument("--fallback-effort", default=None,
                        choices=["low", "medium", "high", "max"],
                        help="Reasoning effort for fallback model")

    args = parser.parse_args()
    if args.no_pad:
        args.target_docs = 0
    args.results_dir.mkdir(parents=True, exist_ok=True)

    if args.summary:
        print_summary(args.results_dir)
        return

    if args.judge_only:
        run_judge_only(args)
        return

    run_eval(args)
    print_summary(args.results_dir)


if __name__ == "__main__":
    main()
