#!/usr/bin/env python3

"""
RLM REPL — the model's toolkit for navigating text programmatically.

This is the REPL environment for the RLM pattern in Claude Code. The model
uses these commands to index, search, read, and chunk text — then decides
what to do next based on results. LLM sub-calls happen via the Agent tool.

Commands:
    rlm_repl.py index <file1> [file2 ...]
    rlm_repl.py search <file1> [file2 ...] --query "terms"
    rlm_repl.py read <file> --start <line> --end <line>
    rlm_repl.py chunk <file1> [file2 ...] [--max-chars N] [--sections 0,3,7]
    rlm_repl.py aggregate <findings_dir> [--output file.json]
"""

import argparse
import json
import re
import sys
from pathlib import Path


# ---------------------------------------------------------------------------
# Index — structural map of each file
# ---------------------------------------------------------------------------

def index_file(filepath):
    """Build a structural map of a text file without reading it into LLM context."""
    path = Path(filepath)
    if not path.exists():
        return {"error": f"File not found: {filepath}"}

    text = path.read_text(encoding="utf-8", errors="replace")
    lines = text.split("\n")
    total_lines = len(lines)
    total_chars = len(text)

    # Find chapter/section boundaries
    sections = []
    heading_patterns = [
        r"^(Chapter|CHAPTER|Part|PART|SECTION|Section)\s+\w",
        r"^(INTRODUCTION|CONCLUSION|PREFACE|FOREWORD|EPILOGUE|APPENDIX|BIBLIOGRAPHY|REFERENCES)\b",
        r"^\d+[\.\)]\s+[A-Z]",
        r"^[IVXLC]+[\.\)]\s+[A-Z]",
    ]
    combined_pattern = "|".join(f"({p})" for p in heading_patterns)

    for i, line in enumerate(lines):
        stripped = line.strip()
        if stripped and re.match(combined_pattern, stripped):
            sections.append({"index": len(sections), "line": i, "heading": stripped[:120]})

    # If no sections found, try looser heading detection (all-caps lines)
    if not sections:
        for i, line in enumerate(lines):
            stripped = line.strip()
            if (
                stripped
                and stripped == stripped.upper()
                and len(stripped) > 3
                and len(stripped) < 80
                and not stripped.startswith("HTTP")
                and re.search(r"[A-Z]{3,}", stripped)
            ):
                sections.append({"index": len(sections), "line": i, "heading": stripped[:120]})

    # Compute section sizes
    for i, sec in enumerate(sections):
        if i + 1 < len(sections):
            next_line = sections[i + 1]["line"]
        else:
            next_line = total_lines
        sec_text = "\n".join(lines[sec["line"]:next_line])
        sec["chars"] = len(sec_text)
        sec["lines"] = next_line - sec["line"]

    return {
        "file": str(path),
        "filename": path.name,
        "total_lines": total_lines,
        "total_chars": total_chars,
        "estimated_pages": total_chars // 2000,
        "estimated_tokens": total_chars // 4,
        "sections": sections[:100],
        "preview_first_10": [l.strip() for l in lines[:10] if l.strip()][:10],
    }


def cmd_index(args):
    results = [index_file(f) for f in args.files]
    print(json.dumps(results if len(results) > 1 else results[0], indent=2))


# ---------------------------------------------------------------------------
# Read — retrieve specific line ranges (the model's context slicing)
# ---------------------------------------------------------------------------

MAX_READ_LINES = 200


def cmd_read(args):
    """Read a specific line range from a file, capped at MAX_READ_LINES.
    Output is pure JSON with text embedded in the 'text' field."""
    path = Path(args.file)
    if not path.exists():
        print(json.dumps({"error": f"File not found: {args.file}"}))
        sys.exit(1)

    lines = path.read_text(encoding="utf-8", errors="replace").split("\n")
    total = len(lines)

    start = max(0, args.start)
    requested_end = min(total, args.end) if args.end and args.end > 0 else start + MAX_READ_LINES
    # Enforce cap regardless of what was requested
    end = min(requested_end, start + MAX_READ_LINES)
    capped = requested_end > end

    selected = lines[start:end]
    text = "\n".join(selected)

    result = {
        "file": str(path),
        "range": f"{start}-{end}",
        "total_lines": total,
        "returned_lines": len(selected),
        "chars": len(text),
        "text": text,
    }
    if capped:
        result["capped"] = True
        result["requested_end"] = requested_end
        result["note"] = f"Capped at {MAX_READ_LINES} lines. Use multiple reads for larger ranges."

    print(json.dumps(result, indent=2))


# ---------------------------------------------------------------------------
# Search — find relevant passages without LLM
# ---------------------------------------------------------------------------

def search_file(filepath, query_terms):
    """Search a text file for paragraphs matching query terms."""
    path = Path(filepath)
    if not path.exists():
        return {"error": f"File not found: {filepath}"}

    text = path.read_text(encoding="utf-8", errors="replace")
    paragraphs = text.split("\n\n")

    terms = [re.escape(t.strip()) for t in query_terms.split() if t.strip()]
    if not terms:
        return {"error": "No search terms provided"}

    pattern = "|".join(terms)
    # Individual term patterns for distinct-term scoring
    term_patterns = [re.compile(re.escape(t.strip()), re.IGNORECASE)
                     for t in query_terms.split() if t.strip()]

    results = []
    char_offset = 0
    for i, para in enumerate(paragraphs):
        if re.search(pattern, para, re.IGNORECASE) and len(para.strip()) > 5:
            line_num = text[:char_offset].count("\n")
            distinct = sum(1 for tp in term_patterns if tp.search(para))
            results.append({
                "paragraph_index": i,
                "line": line_num,
                "chars": len(para),
                "distinct_terms": distinct,
                "match_count": len(re.findall(pattern, para, re.IGNORECASE)),
                "preview": para.strip()[:300],
            })
        char_offset += len(para) + 2

    # Rank by distinct terms matched first, then total match count as tiebreaker
    results.sort(key=lambda r: (r["distinct_terms"], r["match_count"]), reverse=True)

    return {
        "source": str(path),
        "query": query_terms,
        "total_paragraphs": len(paragraphs),
        "matching_paragraphs": len(results),
        "results": results[:50],
    }


def cmd_search(args):
    results = [search_file(f, args.query) for f in args.files]
    print(json.dumps(results if len(results) > 1 else results[0], indent=2))


def search_all_files(directory, query_terms, max_results=20):
    """Search all .txt files in a directory for paragraphs matching query terms.

    Returns top matches across all files, ranked by distinct terms matched
    (then total match count as tiebreaker).
    """
    dirpath = Path(directory)
    if not dirpath.is_dir():
        return {"error": f"Directory not found: {directory}"}

    files = sorted(dirpath.glob("*.txt"))
    if not files:
        return {"error": f"No .txt files in {directory}"}

    all_matches = []
    files_with_matches = 0
    for fpath in files:
        result = search_file(str(fpath), query_terms)
        if "error" in result:
            continue
        if result.get("matching_paragraphs", 0) > 0:
            files_with_matches += 1
            for match in result["results"][:5]:  # top 5 per file
                match["file"] = str(fpath)
                match["filename"] = fpath.name
                all_matches.append(match)

    all_matches.sort(key=lambda r: (r.get("distinct_terms", 0), r["match_count"]), reverse=True)

    return {
        "directory": str(dirpath),
        "query": query_terms,
        "total_files": len(files),
        "files_with_matches": files_with_matches,
        "total_matches": len(all_matches),
        "results": all_matches[:max_results],
    }


def cmd_search_all(args):
    result = search_all_files(args.directory, args.query, max_results=args.max_results)
    print(json.dumps(result, indent=2))


# ---------------------------------------------------------------------------
# Chunk — split files into processable pieces
# ---------------------------------------------------------------------------

def _subdivide_text(text, max_chars):
    """Split text that exceeds max_chars at paragraph boundaries."""
    if len(text) <= max_chars:
        return [text]

    chunks = []
    paragraphs = text.split("\n\n")
    current = []
    current_chars = 0

    for para in paragraphs:
        para_chars = len(para) + 2  # +2 for \n\n
        if current_chars + para_chars > max_chars and current:
            chunks.append("\n\n".join(current))
            current = [para]
            current_chars = para_chars
        else:
            current.append(para)
            current_chars += para_chars

    if current:
        chunks.append("\n\n".join(current))

    # If any chunk is still oversized (single giant paragraph), force-split
    final = []
    for chunk in chunks:
        if len(chunk) > max_chars:
            for i in range(0, len(chunk), max_chars):
                final.append(chunk[i : i + max_chars])
        else:
            final.append(chunk)

    return final


def chunk_file(filepath, max_chars=50000, output_dir=None, section_indices=None):
    """Split a text file into chunks, preferring section boundaries.

    If section_indices is provided, only chunk those sections (targeted chunking).
    Oversized sections are subdivided to enforce max_chars.
    """
    path = Path(filepath)
    if not path.exists():
        return {"error": f"File not found: {filepath}"}

    text = path.read_text(encoding="utf-8", errors="replace")
    stem = path.stem
    lines = text.split("\n")

    if output_dir:
        out = Path(output_dir)
    else:
        out = path.parent / "chunks"
    out.mkdir(parents=True, exist_ok=True)
    # Clear stale chunk files from previous runs
    for stale in out.glob(f"{stem}_chunk_*.txt"):
        stale.unlink()

    index = index_file(filepath)
    section_list = index.get("sections", [])
    section_lines = [s["line"] for s in section_list]

    chunks = []

    # Validate --sections up front, before branching on section count
    if section_indices is not None:
        valid_indices = {s["index"] for s in section_list}
        invalid = [i for i in section_indices if i not in valid_indices and i != -1]
        target_sections = [s for s in section_list if s["index"] in section_indices]

        if invalid:
            print(json.dumps({
                "warning": f"Section indices not found: {invalid}",
                "valid_indices": sorted(valid_indices) if valid_indices else [],
                "detected_sections": len(section_list),
            }), file=sys.stderr)

        if not target_sections and not any(i == -1 for i in section_indices):
            return {
                "source": str(path),
                "error": f"No valid sections matched indices {section_indices}",
                "valid_indices": sorted(valid_indices) if valid_indices else [],
                "detected_sections": len(section_list),
                "total_chunks": 0,
                "chunks": [],
            }
    else:
        target_sections = section_list

    if section_lines and len(section_lines) >= 1:
        # Always include preamble (content before first section)
        if section_indices is None or -1 in (section_indices or []):
            if section_lines[0] > 0:
                preamble = "\n".join(lines[: section_lines[0]])
                if preamble.strip():
                    chunks.extend(_subdivide_text(preamble, max_chars))

        # Process selected sections
        boundaries = section_lines + [len(lines)]
        current_chunk_lines = []
        current_chars = 0

        for sec in target_sections:
            sec_idx = section_list.index(sec)
            sec_start = sec["line"]
            sec_end = boundaries[sec_idx + 1] if sec_idx + 1 < len(boundaries) else len(lines)
            section_text = "\n".join(lines[sec_start:sec_end])

            if section_indices is not None:
                # Targeted mode: each section becomes its own chunk(s)
                chunks.extend(_subdivide_text(section_text, max_chars))
            else:
                # Full mode: merge small sections, split large ones
                if len(section_text) > max_chars:
                    # Flush current accumulator
                    if current_chunk_lines:
                        chunks.append("\n".join(current_chunk_lines))
                        current_chunk_lines = []
                        current_chars = 0
                    # Subdivide the oversized section
                    chunks.extend(_subdivide_text(section_text, max_chars))
                elif current_chars + len(section_text) > max_chars and current_chunk_lines:
                    chunks.append("\n".join(current_chunk_lines))
                    current_chunk_lines = lines[sec_start:sec_end]
                    current_chars = len(section_text)
                else:
                    current_chunk_lines.extend(lines[sec_start:sec_end])
                    current_chars += len(section_text)

        if current_chunk_lines:
            chunks.append("\n".join(current_chunk_lines))
    else:
        # No sections detected: fixed-size chunking at paragraph boundaries
        paragraphs = text.split("\n\n")
        current_chunk = []
        current_chars = 0

        for para in paragraphs:
            para_chars = len(para) + 2
            if current_chars + para_chars > max_chars and current_chunk:
                chunks.append("\n\n".join(current_chunk))
                current_chunk = [para]
                current_chars = para_chars
            else:
                current_chunk.append(para)
                current_chars += para_chars

        if current_chunk:
            chunks.append("\n\n".join(current_chunk))

    # Enforce max_chars on ALL chunks — force-split any that slipped through
    enforced = []
    for chunk_text in chunks:
        if len(chunk_text) > max_chars:
            enforced.extend(_subdivide_text(chunk_text, max_chars))
        else:
            enforced.append(chunk_text)
    chunks = enforced

    # Write chunks to disk
    chunk_meta = []
    for i, chunk_text in enumerate(chunks):
        chunk_filename = f"{stem}_chunk_{i:03d}.txt"
        chunk_path = out / chunk_filename
        chunk_path.write_text(chunk_text, encoding="utf-8")
        chunk_meta.append({
            "chunk_index": i,
            "file": str(chunk_path),
            "source": str(path),
            "source_name": path.name,
            "chars": len(chunk_text),
            "lines": chunk_text.count("\n") + 1,
            "preview": chunk_text[:200].replace("\n", " ").strip(),
        })

    return {
        "source": str(path),
        "source_name": path.name,
        "total_chunks": len(chunks),
        "output_dir": str(out),
        "targeted_sections": section_indices,
        "chunks": chunk_meta,
    }


def cmd_chunk(args):
    section_indices = None
    if args.sections:
        section_indices = [int(s.strip()) for s in args.sections.split(",")]

    results = [chunk_file(f, max_chars=args.max_chars, output_dir=args.output_dir,
                           section_indices=section_indices) for f in args.files]
    all_chunks = []
    for r in results:
        if "chunks" in r:
            all_chunks.extend(r["chunks"])

    output = {
        "sources": results,
        "total_chunks": len(all_chunks),
        "all_chunks": all_chunks,
    }
    print(json.dumps(output, indent=2))


# ---------------------------------------------------------------------------
# Prepare-dispatch — create findings dir and write manifest for agent dispatch
# ---------------------------------------------------------------------------

def cmd_prepare_dispatch(args):
    """Create findings directory and write a dispatch manifest.

    This is the bridge between the REPL toolkit (code) and the agent dispatch
    step (which must happen via Claude Code's Agent tool, not via Python).
    The manifest tells the orchestrating model exactly which chunks to dispatch
    and where to write results.
    """
    chunks_dir = Path(args.chunks_dir)
    if not chunks_dir.exists():
        print(json.dumps({"error": f"Chunks directory not found: {chunks_dir}"}))
        sys.exit(1)

    chunk_files = sorted(chunks_dir.glob("*.txt"))
    if not chunk_files:
        print(json.dumps({"error": f"No .txt chunk files in {chunks_dir}"}))
        sys.exit(1)

    findings_dir = Path(args.findings_dir)
    findings_dir.mkdir(parents=True, exist_ok=True)

    manifest = {
        "chunks_dir": str(chunks_dir),
        "findings_dir": str(findings_dir),
        "question": args.question,
        "total_chunks": len(chunk_files),
        "dispatch": [],
    }

    for chunk_file in chunk_files:
        finding_name = chunk_file.stem + ".json"
        finding_path = findings_dir / finding_name
        manifest["dispatch"].append({
            "chunk_file": str(chunk_file),
            "chunk_name": chunk_file.name,
            "finding_file": str(finding_path),
            "finding_name": finding_name,
            "chars": chunk_file.stat().st_size,
        })

    # Write manifest
    manifest_path = findings_dir / "_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(json.dumps(manifest, indent=2))


# ---------------------------------------------------------------------------
# Aggregate — merge per-chunk findings into structured output
# ---------------------------------------------------------------------------

EXPECTED_KEYS = {"claims", "evidence", "frameworks", "references", "key_passages"}


def cmd_aggregate(args):
    """Aggregate chunk-reader findings, with schema validation and quarantine."""
    findings_dir = Path(args.findings_dir)
    if not findings_dir.exists():
        print(json.dumps({"error": f"Directory not found: {findings_dir}"}))
        sys.exit(1)

    findings_files = sorted(
        f for f in findings_dir.glob("*.json")
        if not f.name.startswith("_")  # skip _manifest.json and other internal files
    )
    if not findings_files:
        print(json.dumps({"error": f"No findings JSON files in {findings_dir} (excluding _-prefixed files)"}))
        sys.exit(1)

    valid_findings = []
    quarantined = []

    for f in findings_files:
        try:
            raw = f.read_text(encoding="utf-8")
            data = json.loads(raw)
        except (json.JSONDecodeError, Exception) as e:
            quarantined.append({"file": f.name, "reason": f"JSON parse error: {e}"})
            continue

        # Schema validation: must be a dict with at least one expected key
        if not isinstance(data, dict):
            quarantined.append({"file": f.name, "reason": f"Expected dict, got {type(data).__name__}"})
            continue

        if not any(k in data for k in EXPECTED_KEYS):
            quarantined.append({"file": f.name, "reason": "No recognized keys (claims/evidence/frameworks/references/key_passages)"})
            continue

        # Validate that expected keys contain lists
        for key in EXPECTED_KEYS:
            val = data.get(key)
            if val is not None and not isinstance(val, list):
                data[key] = []  # Coerce non-list to empty list rather than crash

        if "source_file" not in data:
            data["source_file"] = f.name

        valid_findings.append(data)

    # Group by source
    by_source = {}
    for finding in valid_findings:
        source_file = finding.get("source_file", "unknown")
        source_match = re.match(r"(.+)_chunk_\d+", Path(source_file).stem)
        source = source_match.group(1) if source_match else Path(source_file).stem
        if source not in by_source:
            by_source[source] = {"source": source, "claims": [], "evidence": [], "frameworks": [], "references": [], "key_passages": []}
        for key in EXPECTED_KEYS:
            by_source[source][key].extend(finding.get(key, []))

    # Deduplicate claims
    for source_data in by_source.values():
        seen = set()
        unique = []
        for c in source_data["claims"]:
            text = c.get("claim", "").lower().strip() if isinstance(c, dict) else ""
            if text and text not in seen:
                seen.add(text)
                unique.append(c)
        source_data["claims"] = unique

    # Cross-source aggregation
    cross = {"claims": [], "evidence": [], "frameworks": [], "references": []}
    for source_data in by_source.values():
        for key in cross:
            for item in source_data.get(key, []):
                if isinstance(item, dict):
                    item["source"] = source_data["source"]
                    cross[key].append(item)

    output = {
        "per_source": list(by_source.values()),
        "cross_source": {
            "total_claims": len(cross["claims"]),
            "total_evidence": len(cross["evidence"]),
            "total_frameworks": len(cross["frameworks"]),
            "total_references": len(cross["references"]),
            **cross,
        },
        "sources_processed": len(by_source),
        "chunks_processed": len(valid_findings),
    }

    if quarantined:
        output["quarantined"] = quarantined

    result_json = json.dumps(output, indent=2)

    if args.output:
        Path(args.output).write_text(result_json, encoding="utf-8")
        print(json.dumps({"status": "ok", "output": args.output, "sources": len(by_source),
                          "chunks": len(valid_findings), "quarantined": len(quarantined)}))
    else:
        print(result_json)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="RLM REPL — the model's toolkit for navigating text",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest="command")

    # index
    sp = subparsers.add_parser("index", help="Structural map of text files")
    sp.add_argument("files", nargs="+", help="Text files to index")

    # read
    sp = subparsers.add_parser("read", help="Read specific line range from a file")
    sp.add_argument("file", help="Text file to read from")
    sp.add_argument("--start", "-s", type=int, default=0, help="Start line (0-indexed)")
    sp.add_argument("--end", "-e", type=int, default=None, help="End line (exclusive, default: start+200)")

    # search
    sp = subparsers.add_parser("search", help="Find relevant passages by keyword")
    sp.add_argument("files", nargs="+", help="Text files to search")
    sp.add_argument("--query", "-q", required=True, help="Search terms (space-separated)")

    # search_all
    sp = subparsers.add_parser("search_all", help="Search all .txt files in a directory")
    sp.add_argument("directory", help="Directory containing .txt files to search")
    sp.add_argument("--query", "-q", required=True, help="Search terms (space-separated)")
    sp.add_argument("--max-results", type=int, default=20, help="Max results to return (default: 20)")

    # chunk
    sp = subparsers.add_parser("chunk", help="Split text files into chunk files on disk")
    sp.add_argument("files", nargs="+", help="Text files to chunk")
    sp.add_argument("--max-chars", type=int, default=50000, help="Max chars per chunk (default: 50000, enforced)")
    sp.add_argument("--output-dir", "-o", help="Output directory for chunks")
    sp.add_argument("--sections", help="Comma-separated section indices to chunk (targeted mode)")

    # prepare-dispatch
    sp = subparsers.add_parser("prepare-dispatch", help="Create findings dir and dispatch manifest")
    sp.add_argument("chunks_dir", help="Directory containing chunk .txt files")
    sp.add_argument("findings_dir", help="Directory to create for findings JSON files")
    sp.add_argument("--question", "-q", required=True, help="Research question for chunk-reader agents")

    # aggregate
    sp = subparsers.add_parser("aggregate", help="Merge chunk-reader findings into structured output")
    sp.add_argument("findings_dir", help="Directory containing chunk findings JSON files")
    sp.add_argument("--output", help="Write output to file instead of stdout")

    args = parser.parse_args()
    if not args.command:
        parser.print_help()
        return

    {"index": cmd_index, "read": cmd_read, "search": cmd_search,
     "search_all": cmd_search_all,
     "chunk": cmd_chunk, "prepare-dispatch": cmd_prepare_dispatch,
     "aggregate": cmd_aggregate}[args.command](args)


if __name__ == "__main__":
    main()
