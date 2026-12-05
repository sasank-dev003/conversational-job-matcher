from __future__ import annotations

import json
import os
import re
import sys
from typing import List

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd  # noqa: E402

from src.retriever import Retriever  # noqa: E402
from src.schemas import JobPosting  # noqa: E402

RAW_CSV = "data/raw_jobs.csv"
JOBS_JSONL = "data/jobs_clean.jsonl"


CITIES = [
    "bengaluru", "bangalore", "gurugram", "gurgaon", "hyderabad", "pune",
    "chennai", "mumbai", "delhi", "noida", "remote", "united states", "usa",
    "uk", "london", "germany", "berlin", "canada", "toronto",
]


def _clean_text(val) -> str:
    if not isinstance(val, str):
        return ""
    val = val.replace("\\n", " ").replace("\\r", " ")
    val = re.sub(r"\s+", " ", val).strip()
    return val


def _parse_model_response(val) -> dict:
    if not isinstance(val, str):
        return {}
    val = val.strip()
    if not val.startswith("{"):
        return {}
    try:
        return json.loads(val)
    except json.JSONDecodeError:
        return {}


def _extract_location(desc: str, resp: dict) -> tuple:
    text = (desc + " " + json.dumps(resp)).lower()
    for city in CITIES:
        if re.search(rf"\b{re.escape(city)}\b", text):
            return city.title(), city == "remote"
    return "Not specified", False


def _extract_skills(resp: dict) -> List[str]:
    skills = resp.get("Required Skills", "") or resp.get("Required skills", "") or ""
    if isinstance(skills, str):
        parts = re.split(r"[,;]", skills)
        return [p.strip() for p in parts if p.strip()]
    return []


def _normalize_experience(resp: dict, title: str) -> str:
    exp = resp.get("Experience Level", "") or resp.get("Experience level", "") or ""
    if isinstance(exp, str):
        exp = exp.strip()
        if exp and exp.upper() != "N/A":
            el = exp.lower()
            if any(w in el for w in ["intern", "trainee"]):
                return "intern"
            if any(w in el for w in ["entry", "junior", "no experience", "new college", "recent graduate"]):
                return "entry"
            if any(w in el for w in ["mid", "2-5", "3-5", "2+", "3+", "5+"]):
                return "mid"
            if any(w in el for w in ["senior", "lead", "principal", "manager", "director"]):
                return "senior"
            return "entry"
    t = title.lower()
    if any(w in t for w in ["intern", "trainee"]):
        return "intern"
    if any(w in t for w in ["senior", "lead", "manager", "principal", "director"]):
        return "senior"
    return "entry"


def _extract_compensation(resp: dict):
    comp = resp.get("Compensation and Benefits", "") or ""
    if isinstance(comp, str) and comp.strip() and comp.upper() != "N/A":
        return comp.strip()
    return None


def build() -> None:
    df = pd.read_csv(RAW_CSV, encoding="utf-8", encoding_errors="replace")
    jobs: List[JobPosting] = []
    dropped = 0
    for i, row in df.iterrows():
        title = _clean_text(row.get("position_title", ""))
        company = _clean_text(row.get("company_name", ""))
        description = _clean_text(row.get("job_description", ""))
        if len(description) < 100:
            dropped += 1
            continue
        resp = _parse_model_response(row.get("model_response", ""))

        location, is_remote_from_desc = _extract_location(description, resp)
        # Detect is_remote independently from description text
        text_lower = (description + " " + title + " " + company).lower()
        is_remote = is_remote_from_desc or bool(re.search(r"\bremote\b", text_lower))

        skills = _extract_skills(resp)
        experience = _normalize_experience(resp, title)
        compensation = _extract_compensation(resp)

        job = JobPosting(
            job_id=f"job_{i}",
            title=title or "Untitled Position",
            company=company or "Unknown Company",
            location=location,
            is_remote=is_remote,
            experience_level=experience,
            skills_required=skills,
            compensation=compensation,
            description=description,
        )
        jobs.append(job)

    os.makedirs(os.path.dirname(JOBS_JSONL) or ".", exist_ok=True)
    with open(JOBS_JSONL, "w", encoding="utf-8") as f:
        for j in jobs:
            f.write(j.model_dump_json() + "\n")

    print(f"Wrote {len(jobs)} jobs to {JOBS_JSONL} (dropped {dropped} short rows)")

    # Build embeddings index
    retriever = Retriever(jobs_path=JOBS_JSONL)
    print(f"Built embeddings index: {retriever.embeddings.shape}")   # type: ignore


if __name__ == "__main__":
    build()
