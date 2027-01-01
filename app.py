from __future__ import annotations

import datetime as dt
import sys
import time
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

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


class CandidateProfile(BaseModel):
    model_config = ConfigDict(extra="allow")

    candidate_id: str | None = None
    current_title: str | None = None
    headline: str | None = None
    summary: str | None = None
    current_industry: str | None = None
    location: str | None = None
    years_of_experience: float | int | str | None = None


class CandidateSkill(BaseModel):
    model_config = ConfigDict(extra="allow")

    name: str | None = None
    proficiency: str | None = None
    duration_months: float | int | str | None = None
    endorsements: float | int | str | None = None


class CareerHistoryItem(BaseModel):
    model_config = ConfigDict(extra="allow")

    title: str | None = None
    description: str | None = None
    industry: str | None = None
    duration_months: float | int | str | None = None


class EducationItem(BaseModel):
    model_config = ConfigDict(extra="allow")

    tier: str | None = None


class CertificationItem(BaseModel):
    model_config = ConfigDict(extra="allow")

    name: str | None = None
    issuer: str | None = None


class RedrobSignals(BaseModel):
    model_config = ConfigDict(extra="allow")

    last_active_date: str | None = None
    notice_period_days: float | int | str | None = None
    recruiter_response_rate: float | int | str | None = None
    avg_response_time_hours: float | int | str | None = None
    interview_completion_rate: float | int | str | None = None
    offer_acceptance_rate: float | int | str | None = None
    open_to_work_flag: bool | None = None
    github_activity_score: float | int | str | None = None
    saved_by_recruiters_30d: float | int | str | None = None
    profile_completeness_score: float | int | str | None = None
    skill_assessment_scores: dict[str, float | int | str] = Field(default_factory=dict)


class CandidateInput(BaseModel):
    model_config = ConfigDict(extra="allow")

    candidate_id: str | None = None
    profile: CandidateProfile | None = None
    skills: list[CandidateSkill] | None = None
    career_history: list[CareerHistoryItem] | None = None
    education: list[EducationItem] | None = None
    certifications: list[CertificationItem] | None = None
    redrob_signals: RedrobSignals | None = None


class RankRequest(BaseModel):
    candidates: list[CandidateInput] = Field(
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
    candidate_dicts = [c.model_dump() for c in request.candidates]
    as_of = request.as_of_date or discover_as_of(candidate_dicts)
    ranked = rank_candidates(candidate_dicts, as_of=as_of, limit=request.top_k)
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
