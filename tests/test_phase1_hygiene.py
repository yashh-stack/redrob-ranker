from __future__ import annotations

import asyncio
import csv
import datetime as dt
import json
import math
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

REPO_ROOT = Path(__file__).parent.parent
SRC_PATH = str(REPO_ROOT / "src")
if SRC_PATH not in sys.path:
    sys.path.insert(0, SRC_PATH)
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app import RankRequest, RedrobSignals, app
from ranker.engine import assessment_score, safe_float
from ranker.main import (
    bm25_scores,
    rank_candidates,
    sanitize_csv_cell,
    stream_jsonl,
    write_output,
)
from scripts.validate import validate_submission


def _make_candidate(cid: str = "CAND_0000001", title: str = "ML Engineer") -> dict:
    return {
        "candidate_id": cid,
        "profile": {
            "current_title": title,
            "headline": "AI and RAG engineer",
            "summary": "Production ML systems",
            "years_of_experience": 5,
            "current_industry": "Software",
        },
        "skills": [
            {"name": "Python", "proficiency": "expert", "duration_months": 48, "endorsements": 10},
            {"name": "RAG", "proficiency": "advanced", "duration_months": 24, "endorsements": 5},
        ],
        "career_history": [
            {
                "title": title,
                "description": "Built RAG pipelines",
                "industry": "Software",
                "duration_months": 36,
            }
        ],
        "education": [{"tier": "tier_1"}],
        "redrob_signals": {
            "last_active_date": "2026-05-20",
            "notice_period_days": 15,
            "recruiter_response_rate": 0.9,
            "avg_response_time_hours": 6,
            "interview_completion_rate": 0.9,
            "offer_acceptance_rate": 0.8,
            "open_to_work_flag": True,
            "github_activity_score": 80,
            "profile_completeness_score": 95,
            "skill_assessment_scores": {"python": 92},
        },
    }


@pytest.mark.parametrize(
    "bad_value",
    [float("nan"), float("inf"), float("-inf"), "nan", "NaN", "inf", "-inf", "Infinity"],
)
def test_safe_float_rejects_non_finite_values(bad_value):
    assert safe_float(bad_value, default=4.2) == 4.2
    assert math.isfinite(safe_float(bad_value, default=0.0))


@pytest.mark.parametrize("score_str", ["nan", "inf", "-inf"])
def test_validate_submission_rejects_non_finite_scores_unnormalized(tmp_path: Path, score_str: str):
    csv_path = tmp_path / "submission.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["candidate_id", "rank", "score", "reasoning"])
        for rank in range(1, 101):
            val = score_str if rank == 1 else "0.5"
            writer.writerow([f"CAND_{rank:07d}", rank, val, "Valid reasoning"])

    errors = validate_submission(csv_path, require_normalized=False)
    assert any("score must be finite" in err for err in errors)


def test_bm25_scores_empty_candidates_returns_empty_list():
    assert bm25_scores([]) == []


def test_rank_candidates_empty_and_all_disqualified_returns_empty():
    as_of = dt.date(2026, 5, 27)
    assert rank_candidates([], as_of) == []
    disqualified = [_make_candidate("CAND_0000001", title="Sales Executive")]
    assert rank_candidates(disqualified, as_of) == []


def test_rank_candidates_deduplicates_candidate_ids():
    first = _make_candidate("CAND_0000001", title="ML Engineer")
    second = _make_candidate("CAND_0000001", title="AI Engineer")
    third = _make_candidate("CAND_0000002", title="ML Engineer")

    ranked = rank_candidates([first, second, third], dt.date(2026, 5, 27))
    ids = [entry[1] for entry in ranked]
    assert len(ids) == 2
    assert set(ids) == {"CAND_0000001", "CAND_0000002"}
    kept_first = next(entry[2] for entry in ranked if entry[1] == "CAND_0000001")
    assert kept_first["profile"]["current_title"] == "ML Engineer"


def test_stream_jsonl_warns_and_skips_malformed_and_non_dict_lines(tmp_path: Path, capsys):
    jsonl = tmp_path / "candidates.jsonl"
    jsonl.write_text(
        '{"candidate_id": "CAND_0000001"}\n'
        "{not valid json}\n"
        "[1, 2, 3]\n"
        '{"candidate_id": "CAND_0000002"}\n',
        encoding="utf-8",
    )

    records = list(stream_jsonl(jsonl))
    stderr = capsys.readouterr().err

    assert len(records) == 2
    assert [r["candidate_id"] for r in records] == ["CAND_0000001", "CAND_0000002"]
    assert "line 2" in stderr
    assert "line 3" in stderr
    assert "skipped 2 malformed record(s)" in stderr


@pytest.mark.parametrize(
    "raw",
    ["=SUM(A1:A2)", "+1+1", "-cmd|' /C calc'!A0", "@SUM(1,2)", "\t=1+1", "\r=1+1"],
)
def test_sanitize_csv_cell_prefixes_formula_triggers(raw: str):
    assert sanitize_csv_cell(raw) == f"'{raw}"


def test_write_output_neutralizes_csv_formula_injection(tmp_path: Path):
    out = tmp_path / "out.csv"
    cand = _make_candidate("=CAND_3", title="=HYPERLINK('http://evil')")
    as_of = dt.date(2026, 5, 27)
    ranked = rank_candidates([cand], as_of)

    write_output(ranked, out)
    with out.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.reader(handle))

    assert len(rows) == 2
    assert rows[1][0].startswith("'=CAND_3")
    assert rows[1][3].startswith("'=HYPERLINK")


def test_rank_request_schema_validates_nested_types_and_allows_extras():
    valid = _make_candidate()
    valid["extra_top_field"] = "allowed"
    valid["profile"]["extra_profile_field"] = 123
    req = RankRequest(candidates=[valid])
    assert len(req.candidates) == 1

    with pytest.raises(ValidationError):
        RankRequest(candidates=[{"candidate_id": "CAND_1", "profile": "not-a-dict"}])

    with pytest.raises(ValidationError):
        RankRequest(candidates=[{"candidate_id": "CAND_1", "skills": "not-a-list"}])

    with pytest.raises(ValidationError):
        RankRequest(candidates=[{"candidate_id": "CAND_1", "redrob_signals": {"open_to_work_flag": "not-bool"}}])


def _asgi_post_json(path: str, payload: dict) -> tuple[int, dict]:
    body = json.dumps(payload).encode("utf-8")
    sent = False
    status_code = 0
    response_chunks: list[bytes] = []

    async def receive() -> dict:
        nonlocal sent
        if not sent:
            sent = True
            return {"type": "http.request", "body": body, "more_body": False}
        return {"type": "http.disconnect"}

    async def send(message: dict) -> None:
        nonlocal status_code
        if message["type"] == "http.response.start":
            status_code = message["status"]
        elif message["type"] == "http.response.body":
            response_chunks.append(message.get("body", b""))

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": path,
        "raw_path": path.encode("ascii"),
        "query_string": b"",
        "headers": [(b"content-type", b"application/json")],
        "client": ("127.0.0.1", 12345),
        "server": ("testserver", 80),
    }

    asyncio.run(app(scope, receive, send))
    return status_code, json.loads(b"".join(response_chunks).decode("utf-8"))


def test_bm25_scores_and_rank_candidates_handle_empty_text_corpus():
    blank = [{"candidate_id": "CAND_1"}]
    assert bm25_scores(blank) == [0.0]

    ranked = rank_candidates(blank, dt.date(2026, 5, 27))
    assert len(ranked) == 1
    assert ranked[0][1] == "CAND_1"
    assert math.isfinite(ranked[0][0])


def test_post_rank_handles_candidate_with_no_text_fields():
    status, data = _asgi_post_json("/rank", {"candidates": [{"candidate_id": "CAND_1"}]})
    assert status == 200
    assert data["count"] == 1
    assert data["results"][0]["candidate_id"] == "CAND_1"
    assert math.isfinite(data["results"][0]["score"])


def test_skill_assessment_scores_none_handled_gracefully():
    sig = RedrobSignals(skill_assessment_scores=None)
    assert sig.skill_assessment_scores is None

    cand = {
        "candidate_id": "CAND_1",
        "redrob_signals": {"skill_assessment_scores": None},
    }
    assert assessment_score(cand) == (0.0, 0.0)

    req = RankRequest(candidates=[cand])
    assert len(req.candidates) == 1

    status, data = _asgi_post_json("/rank", {"candidates": [cand]})
    assert status == 200
    assert data["count"] == 1
    assert data["results"][0]["candidate_id"] == "CAND_1"

