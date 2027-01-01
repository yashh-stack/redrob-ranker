from __future__ import annotations

import argparse
import csv
import datetime as dt
import heapq
import json
import sys
import time
from pathlib import Path

from .engine import (
    AI_TERMS,
    build_reasoning,
    candidate_id,
    fast_domain_score,
    full_text,
    is_disqualified,
    normalise_scores,
    parse_date,
    score_candidate,
    signals,
)

PRE_FILTER_K = 10000

_CSV_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")


def sanitize_csv_cell(value: object) -> str:
    text = str(value)
    return f"'{text}" if text.startswith(_CSV_FORMULA_PREFIXES) else text


def stream_jsonl(path):
    skipped = 0
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                skipped += 1
                print(f"[warn] skipping malformed JSON on line {line_no}: {exc}", file=sys.stderr)
                continue
            if not isinstance(record, dict):
                skipped += 1
                print(f"[warn] skipping non-object JSON on line {line_no}", file=sys.stderr)
                continue
            yield record
    if skipped:
        print(f"[warn] skipped {skipped} malformed record(s) from {path}", file=sys.stderr)

def bm25_scores(candidates):
    if not candidates:
        return []
    from rank_bm25 import BM25Okapi
    corpus = [full_text(c).split() for c in candidates]
    if not any(corpus):
        return [0.0] * len(candidates)
    query = list(dict.fromkeys(" ".join(AI_TERMS).split()))
    return BM25Okapi(corpus).get_scores(query).tolist()

def rank_candidates(candidates, as_of, limit=None, prefilter_k=PRE_FILTER_K):
    seen_ids: set[str] = set()
    eligible = []
    for c in candidates:
        cid = candidate_id(c)
        if not cid or cid in seen_ids or is_disqualified(c):
            continue
        seen_ids.add(cid)
        eligible.append(c)
    candidates = eligible
    if len(candidates) < 500:
        survivors = list(candidates)
    else:
        heap = []
        for i, c in enumerate(candidates):
            item = (fast_domain_score(c), i, c)
            if len(heap) < prefilter_k: heapq.heappush(heap, item)
            elif item[0] > heap[0][0]: heapq.heapreplace(heap, item)
        survivors = [x[2] for x in heap]
        print(f"[stage1] pre-filter done: {len(survivors)} survivors", file=sys.stderr)
    if not survivors:
        return []
    bm25 = bm25_scores(survivors); high = max(bm25) if bm25 else 0.0
    ranked = []
    for c, value in zip(survivors, bm25):
        if not candidate_id(c): continue
        raw, features = score_candidate(c, as_of, min(10.0, value / high * 10.0) if high else 0.0)
        ranked.append((raw, candidate_id(c), c, features))
    ranked.sort(key=lambda x: (-x[0], x[1]))
    return ranked if limit is None else ranked[:limit]

def write_output(entries, out):
    normalized = normalise_scores(entries); out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as h:
        writer = csv.writer(h, lineterminator="\n"); writer.writerow(["candidate_id", "rank", "score", "reasoning"])
        for rank, (_, cid, cand, feat, norm) in enumerate(normalized, 1):
            writer.writerow([sanitize_csv_cell(cid), rank, f"{norm:.6f}", sanitize_csv_cell(build_reasoning(cand, feat, rank, norm))])

def discover_as_of(candidates):
    dates = [parse_date(signals(c).get("last_active_date")) for c in candidates]
    return max((d for d in dates if d), default=dt.date(2026, 5, 31))

def run_cli():
    parser = argparse.ArgumentParser(description="Rank Redrob candidates for the India Runs AI Engineer role.")
    parser.add_argument("--candidates", type=Path); parser.add_argument("--out", type=Path); parser.add_argument("--topk", type=int, default=100, help="number of ranked rows to write (100 for challenge submissions)"); parser.add_argument("--prefilter-k", type=int, default=PRE_FILTER_K); parser.add_argument("--as-of-date", type=dt.date.fromisoformat); parser.add_argument("--sample", action="store_true")
    args = parser.parse_args(); start = time.monotonic()
    if not args.candidates: args.candidates = Path("sample_candidates.json") if args.sample else None
    if not args.candidates or not args.candidates.is_file(): parser.error("candidate file not found; pass --candidates PATH")
    if args.sample:
        candidates = json.loads(args.candidates.read_text(encoding="utf-8")); ranked = rank_candidates(candidates, args.as_of_date or dt.date(2026, 5, 31), prefilter_k=args.prefilter_k); write_output(ranked, args.out or Path("test_sample.csv")); print(f"Sample complete: ranked={len(ranked)}, output={args.out or Path('test_sample.csv')}"); return
    if not args.out: parser.error("--out is required")
    if args.topk < 100 or args.prefilter_k < 100: parser.error("--topk and --prefilter-k must be at least 100")
    candidates = list(stream_jsonl(args.candidates)); ranked = rank_candidates(candidates, args.as_of_date or discover_as_of(candidates), args.topk, args.prefilter_k)
    if len(ranked) < 100: raise SystemExit(f"Only {len(ranked)} eligible candidates; 100 required")
    write_output(ranked, args.out); print(f"[stage2] scoring done in {time.monotonic()-start:.1f}s", file=sys.stderr); print(f"Completed: scanned={len(candidates):,}, output={len(ranked)}")
