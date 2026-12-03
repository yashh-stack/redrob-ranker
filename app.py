from __future__ import annotations

import datetime as dt
import sys
import time
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

SRC_PATH = str(Path(__file__).parent / "src")
if SRC_PATH not in sys.path:
    sys.path.insert(0, SRC_PATH)

from ranker.engine import build_reasoning, normalise_scores
from ranker.main import discover_as_of, rank_candidates

BENCHMARK_100K_TELEMETRY = {
    "dataset": "100,000 candidates JSONL (India Runs 2026 Track 1)",
    "elapsed_seconds": 71.8,
    "prefilter_k": 10000,
    "stage1": "bounded_min_heap",
    "stage2": "bm25_okapi_plus_structured_signals",
    "hardware": "CPU-only",
    "uses_gpu": False,
}

MAX_INTERACTIVE_BATCH = 200


class RankRequest(BaseModel):
    candidates: list[dict[str, Any]] = Field(
        ...,
        min_length=1,
        max_length=MAX_INTERACTIVE_BATCH,
        description=f"Interactive batch of candidate JSON objects (max {MAX_INTERACTIVE_BATCH}).",
    )
    top_k: int = Field(default=10, ge=1, le=MAX_INTERACTIVE_BATCH)
    as_of_date: dt.date | None = Field(default=None, description="Optional ISO date for recency scoring.")


class RankedCandidate(BaseModel):
    candidate_id: str
    rank: int
    score: float
    raw_score: float
    reasoning: str


class RankResponse(BaseModel):
    count: int
    elapsed_ms: float
    results: list[RankedCandidate]
    benchmark_100k_jsonl: dict[str, Any]


app = FastAPI(
    title="RedRob Candidate Ranker API",
    version="1.1.0",
    description=(
        "Deterministic CPU-only BM25 + structured-signal candidate ranker. "
        "Interactive /rank endpoint capped at 200 candidates; offline 100k JSONL benchmarked at 71.8s on CPU."
    ),
)


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "service": "redrob-ranker",
        "mode": "cpu-deterministic",
        "max_interactive_batch": MAX_INTERACTIVE_BATCH,
        "benchmark_100k_jsonl": BENCHMARK_100K_TELEMETRY,
    }


@app.post("/rank", response_model=RankResponse)
def rank_batch(request: RankRequest) -> RankResponse:
    t0 = time.perf_counter()
    as_of = request.as_of_date or discover_as_of(request.candidates)
    ranked = rank_candidates(request.candidates, as_of=as_of, limit=request.top_k)
    if not ranked:
        raise HTTPException(
            status_code=422,
            detail="No eligible candidates after validation/disqualification filtering.",
        )

    normalized = normalise_scores(ranked)
    results = [
        RankedCandidate(
            candidate_id=cid,
            rank=rank,
            score=round(float(norm), 6),
            raw_score=round(float(raw), 4),
            reasoning=build_reasoning(cand, feat, rank, norm),
        )
        for rank, (raw, cid, cand, feat, norm) in enumerate(normalized, 1)
    ]
    elapsed_ms = round((time.perf_counter() - t0) * 1000, 3)
    return RankResponse(
        count=len(results),
        elapsed_ms=elapsed_ms,
        results=results,
        benchmark_100k_jsonl=BENCHMARK_100K_TELEMETRY,
    )
