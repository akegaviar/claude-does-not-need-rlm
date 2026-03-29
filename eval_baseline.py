#!/usr/bin/env python3
"""BrowseComp-Plus Baseline Eval — Claude Code native agentic tools.

Runs `claude -p` with grep/read/glob on the same 1000-doc queries used by
the RLM pipeline. No orchestration, no REPL, no sub-LM — just one claude
invocation per query.

Usage:
    # Opus on the same 150 queries as the RLM run
    python3 browsecomp-plus/baseline_eval.py \
        --manifest browsecomp-plus/results/routed-150/sample_manifest.json \
        --model opus --parallel 4 \
        --results-dir browsecomp-plus/results/baseline-opus-150/

    # Sonnet on same 150
    python3 browsecomp-plus/baseline_eval.py \
        --manifest browsecomp-plus/results/routed-150/sample_manifest.json \
        --model sonnet --parallel 4 \
        --results-dir browsecomp-plus/results/baseline-sonnet-150/

    # Single query test
    python3 browsecomp-plus/baseline_eval.py --query-id 785 --model opus \
        --results-dir browsecomp-plus/results/baseline-test/
"""

import argparse
import json
import os
import re
import subprocess
import sys
import time
import threading
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DATA_FILE = None  # Required: pass --data-file
DOCS_BASE = None  # Set from args
OAUTH_TOKEN = os.environ.get("CLAUDE_CODE_OAUTH_TOKEN", "")

# Same grader as rlm_eval.py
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

def load_queries(data_file):
    queries = []
    with open(data_file, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                queries.append(json.loads(line))
    return queries


def load_processed_ids(output_path):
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
    with _jsonl_lock:
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()


# ---------------------------------------------------------------------------
# Judge (same as rlm_eval.py)
# ---------------------------------------------------------------------------

def judge_answer(question, model_response, gold_answer, judge_model="sonnet"):
    """Judge using BrowseComp-Plus grader template."""
    # Import claude_call from rlm/runner.py
    sys.path.insert(0, str(Path(__file__).resolve().parent / "rlm"))
    from runner import claude_call

    prompt = GRADER_TEMPLATE.format(
        question=question,
        response=model_response,
        correct_answer=gold_answer,
    )
    try:
        response, _, _ = claude_call(prompt, model=judge_model, timeout=120)
        correct_match = re.search(r"correct:\s*(yes|no)", response, re.IGNORECASE)
        is_correct = correct_match.group(1).lower() == "yes" if correct_match else False
        return {"correct": is_correct, "reason": response.strip()[:2000]}
    except Exception as e:
        return {"correct": False, "reason": f"Judge error: {type(e).__name__}: {e}"}


# ---------------------------------------------------------------------------
# Baseline runner
# ---------------------------------------------------------------------------

def run_baseline_query(query_id, query_text, docs_dir, model, timeout=600, effort=None):
    """Run claude -p on a single query with native tools."""
    num_docs = len(os.listdir(docs_dir))

    prompt = f"""You have {num_docs} text documents in the current directory.

Your task: find the answer to this question by searching through the documents.

QUESTION: {query_text}

Use Grep to search for keywords across documents, Read to examine matching files, and Glob to find files by pattern. When you find the answer, give your final answer on the LAST line in exactly this format:
FINAL_ANSWER: <your answer>"""

    env = os.environ.copy()
    if OAUTH_TOKEN:
        env['CLAUDE_CODE_OAUTH_TOKEN'] = OAUTH_TOKEN
    env['PATH'] = '/opt/homebrew/bin:' + env.get('PATH', '')

    start = time.time()
    timed_out = False
    try:
        cmd = ['claude', '-p', prompt, '--model', model,
               '--allowedTools', 'Read,Glob,Grep']
        if effort:
            cmd.extend(['--effort', effort])
        result = subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout, env=env,
            cwd=docs_dir,
        )
        output = result.stdout
        stderr = result.stderr
    except subprocess.TimeoutExpired:
        output = ""
        stderr = f"TIMEOUT after {timeout}s"
        timed_out = True
    elapsed = time.time() - start

    # Extract final answer (scan from end)
    final_answer = None
    if output.strip():
        for line in output.strip().split('\n')[::-1]:
            if 'FINAL_ANSWER:' in line:
                final_answer = line.split('FINAL_ANSWER:')[-1].strip()
                break
        # If no FINAL_ANSWER line, use the last non-empty line
        if final_answer is None:
            for line in output.strip().split('\n')[::-1]:
                if line.strip():
                    final_answer = line.strip()
                    break

    return {
        "response": final_answer or "",
        "elapsed": round(elapsed, 1),
        "timed_out": timed_out,
        "output": output[:10000],  # Save first 10K chars of raw output
        "output_length": len(output),
    }


# ---------------------------------------------------------------------------
# Per-query worker
# ---------------------------------------------------------------------------

def _run_single_query(q, docs_dir, args_dict):
    """Run baseline on a single query, judge, return record."""
    result = run_baseline_query(
        q["query_id"], q["query"], docs_dir,
        model=args_dict["model"],
        timeout=args_dict["timeout"],
        effort=args_dict.get("effort"),
    )

    # Judge
    if result["timed_out"] or not result["response"]:
        correct = False
        reason = f"Timed out after {args_dict['timeout']}s" if result["timed_out"] else "No answer produced"
    else:
        judge_result = judge_answer(
            q["query"], result["response"], q["answer"],
            judge_model=args_dict["judge_model"],
        )
        correct = judge_result["correct"]
        reason = judge_result["reason"]

    record = {
        "query_id": q["query_id"],
        "query": q["query"],
        "answer": q["answer"],  # gold answer
        "model_answer": result["response"][:5000],
        "method": f"claude-code-{args_dict['model']}-baseline",
        "model": args_dict["model"],
        "correct": correct,
        "reason": reason,
        "elapsed": result["elapsed"],
        "timed_out": result["timed_out"],
        "output": result["output"],
        "output_length": result["output_length"],
        "timestamp": datetime.now().isoformat(),
    }
    return record


# ---------------------------------------------------------------------------
# Doc preparation (reuse from rlm_eval if docs exist, else prepare)
# ---------------------------------------------------------------------------

_CORPUS = None

def _load_corpus():
    global _CORPUS
    if _CORPUS is None:
        from datasets import load_dataset
        print("  Loading BrowseComp-Plus corpus (100K docs)...")
        ds = load_dataset("Tevatron/browsecomp-plus-corpus", split="train")
        _CORPUS = {str(doc["docid"]): doc for doc in ds}
        print(f"  Corpus loaded: {len(_CORPUS)} docs")
    return _CORPUS


def prepare_query_docs(query_row, docs_dir, target_docs=1000):
    """Write individual doc files, padded to target_docs. Returns (dir, file_paths)."""
    import random
    qid = query_row["query_id"]
    query_doc_dir = docs_dir / f"query_{qid}"

    # Skip if already prepared
    if query_doc_dir.exists():
        existing = sorted(query_doc_dir.glob("*.txt"))
        if len(existing) >= 10:
            return query_doc_dir, [str(p) for p in existing]

    query_doc_dir.mkdir(parents=True, exist_ok=True)

    # Write gold + evidence + negative docs
    written_ids = set()
    file_paths = []
    for field in ["gold_docs", "evidence_docs", "negative_docs"]:
        for doc in (query_row.get(field) or []):
            if not isinstance(doc, dict):
                continue
            docid = str(doc.get("docid", ""))
            if docid in written_ids:
                continue
            written_ids.add(docid)
            path = query_doc_dir / f"doc_{docid}.txt"
            if not path.exists():
                path.write_text(doc.get("text", ""), encoding="utf-8")
            file_paths.append(str(path))

    # Pad with corpus docs (seeded by query_id for deterministic padding)
    if target_docs > 0 and len(file_paths) < target_docs:
        import random as _rng
        corpus = _load_corpus()
        available = [did for did in corpus if did not in written_ids]
        _rng.Random(qid).shuffle(available)
        for did in available[:target_docs - len(file_paths)]:
            path = query_doc_dir / f"doc_{did}.txt"
            if not path.exists():
                path.write_text(corpus[did].get("text", ""), encoding="utf-8")
            file_paths.append(str(path))
            written_ids.add(did)

    return query_doc_dir, file_paths


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def run_eval(args):
    queries = load_queries(args.data_file)
    print(f"Loaded {len(queries)} queries")

    # Filter by manifest, query IDs, or random sample
    if args.manifest:
        with open(args.manifest) as f:
            manifest_ids = set(json.load(f))
        manifest_ids_str = {str(x) for x in manifest_ids}
        queries = [q for q in queries if str(q["query_id"]) in manifest_ids_str]
        print(f"Using manifest: {len(queries)} queries")
    if args.query_id:
        id_set = {str(x) for x in args.query_id}
        queries = [q for q in queries if str(q["query_id"]) in id_set]
    if args.random_sample:
        import random
        manifest_path = args.results_dir / "sample_manifest.json"
        if manifest_path.exists():
            with open(manifest_path) as f:
                sampled_ids = set(json.load(f))
            queries = [q for q in queries if q["query_id"] in sampled_ids]
            print(f"Resumed sample from manifest: {len(queries)} queries")
        elif args.random_sample < len(queries):
            queries = random.sample(queries, args.random_sample)
            args.results_dir.mkdir(parents=True, exist_ok=True)
            with open(manifest_path, "w") as f:
                json.dump([q["query_id"] for q in queries], f)
            print(f"Randomly sampled {len(queries)} queries (manifest saved)")
    if args.limit:
        queries = queries[:args.limit]

    # Resume
    output_path = args.results_dir / "baseline_browsecomp.jsonl"
    processed_ids = load_processed_ids(output_path)
    remaining = [q for q in queries if q["query_id"] not in processed_ids
                 and str(q["query_id"]) not in processed_ids]

    if not remaining:
        print(f"All {len(queries)} queries already processed")
        return

    print(f"Processing {len(remaining)}/{len(queries)} queries "
          f"({len(processed_ids)} already done), parallel={args.parallel}, model={args.model}")

    docs_dir = args.results_dir / "docs"
    args_dict = {
        "model": args.model,
        "judge_model": args.judge_model,
        "timeout": args.timeout,
        "effort": args.effort,
    }

    # Check if docs already exist from RLM run
    rlm_docs = Path(args.rlm_docs) if args.rlm_docs else None

    # Prepare docs
    prepared = []
    for q in remaining:
        # Try to reuse docs from RLM run
        if rlm_docs:
            existing_dir = rlm_docs / f"query_{q['query_id']}"
            if existing_dir.exists() and len(list(existing_dir.glob("*.txt"))) >= 100:
                prepared.append((q, str(existing_dir)))
                continue
        # Otherwise prepare fresh
        query_doc_dir, _ = prepare_query_docs(q, docs_dir, target_docs=args.target_docs)
        prepared.append((q, str(query_doc_dir)))
        print(f"  Prepared Q{q['query_id']}")

    print(f"All {len(prepared)} queries prepared")

    # Run in parallel
    correct_count = 0
    total = 0

    with ProcessPoolExecutor(max_workers=args.parallel) as pool:
        futures = {
            pool.submit(_run_single_query, q, docs_dir_str, args_dict): q
            for q, docs_dir_str in prepared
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
                    "method": f"claude-code-{args.model}-baseline",
                    "model": args.model,
                    "correct": False,
                    "reason": f"Process error: {e}",
                    "elapsed": 0,
                    "timed_out": False,
                    "output": "",
                    "output_length": 0,
                    "timestamp": datetime.now().isoformat(),
                }

            if record.get("correct"):
                correct_count += 1

            append_jsonl(output_path, record)

            status = "CORRECT" if record["correct"] else ("TIMEOUT" if record.get("timed_out") else "WRONG")
            print(f"\n[{total}/{len(remaining)}] Q{record['query_id']}: "
                  f"{status} ({record['elapsed']}s)", flush=True)
            print(f"  Model: {record.get('model_answer', '')[:120]}")
            print(f"  Gold:  {record.get('answer', '')}")

    if total > 0:
        print(f"\nResult: {correct_count}/{total} correct ({correct_count/total*100:.1f}%)")

    # Summary
    print_summary(args.results_dir)


def print_summary(results_dir):
    path = results_dir / "baseline_browsecomp.jsonl"
    if not path.exists():
        print("No results found")
        return

    correct = total = errors = timeouts = 0
    total_time = 0.0

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            total += 1
            if r.get("timed_out"):
                timeouts += 1
            elif r.get("correct"):
                correct += 1
            total_time += r.get("elapsed", 0)

    answered = total - timeouts
    acc = correct / total * 100 if total > 0 else 0
    avg_time = total_time / total if total > 0 else 0

    print(f"\n{'='*60}")
    print(f"BrowseComp-Plus Baseline Results")
    print(f"{'='*60}")
    print(f"Total:      {total}")
    print(f"Correct:    {correct}")
    print(f"Wrong:      {answered - correct}")
    print(f"Timeouts:   {timeouts}")
    print(f"Accuracy:   {acc:.1f}% ({correct}/{total})")
    print(f"Avg time:   {avg_time:.1f}s")
    print(f"{'='*60}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="BrowseComp-Plus Baseline Eval — Claude Code native tools")

    parser.add_argument("--data-file", type=Path, required=True,
                        help="Path to browsecomp_plus.jsonl (from prepare_data.py)")
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--model", default="opus", help="Claude model (opus, sonnet, haiku)")
    parser.add_argument("--effort", default=None, choices=["low", "medium", "high", "max"],
                        help="Reasoning effort (default: Claude Code default, which is high)")
    parser.add_argument("--judge-model", default="sonnet")
    parser.add_argument("--timeout", type=int, default=600, help="Timeout per query in seconds")
    parser.add_argument("--parallel", type=int, default=4)
    parser.add_argument("--query-id", nargs="+", help="Run specific query ID(s)")
    parser.add_argument("--random-sample", type=int,
                        help="Randomly sample N queries (paper uses 150)")
    parser.add_argument("--manifest", type=Path,
                        help="JSON file with list of query IDs (reuse from a previous run)")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--target-docs", type=int, default=1000)
    parser.add_argument("--rlm-docs", type=str, help="Path to existing docs dir to reuse")

    args = parser.parse_args()
    args.results_dir.mkdir(parents=True, exist_ok=True)

    run_eval(args)


if __name__ == "__main__":
    main()
