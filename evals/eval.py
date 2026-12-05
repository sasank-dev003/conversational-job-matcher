from __future__ import annotations

import json
import os
import sys
import time
from typing import Any, Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.agent import JobAgent  # noqa: E402
from src.memory import MemoryStore  # noqa: E402
from src.retriever import Retriever  # noqa: E402
from src.schemas import AgentResponse, UserPreferenceProfile  # noqa: E402

TEST_CASES_PATH = "evals/test_cases.json"


def load_cases() -> dict:
    with open(TEST_CASES_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def run_case(agent: JobAgent, session_id: str, query: str) -> AgentResponse:
    return agent.chat(session_id, query)


def constraint_compliance(
    response: AgentResponse,
    retriever: Retriever,
    locations: list[str],
    excluded: list[str],
) -> float:
    if not response.matches:
        return 1.0
    loc_l = [l.lower() for l in locations]
    exc_l = [e.lower() for e in excluded]
    ok = 0
    for m in response.matches:
        job = retriever.get_job(m.job_id)
        text = ((job.title if job else m.title) + " " + (job.company if job else m.company) + " " + (job.location if job else m.location)).lower()
        if any(exc and exc in text for exc in exc_l):
            continue
        if loc_l:
            job_loc = (job.location if job else m.location).lower()
            # "Not specified" = unknown location, treat as compliant
            if job_loc == "not specified":
                pass
            elif any(l and l in job_loc for l in loc_l):
                pass
            elif any("remote" in l for l in loc_l) and (job.is_remote if job else False):
                pass
            else:
                continue
        ok += 1
    return ok / len(response.matches)


def edge_case_accuracy(response: AgentResponse, should_have_matches: bool) -> float:
    """1.0 if should_have_matches matches reality, 0.0 otherwise."""
    has_matches = len(response.matches) > 0
    return 1.0 if has_matches == should_have_matches else 0.0


def groundedness_llm(client, model: str, response: AgentResponse, query: str, retriever: Retriever, extra_body: Optional[dict] = None) -> float:
    if not response.matches:
        return 1.0
    job_details = []
    for i, m in enumerate(response.matches, 1):
        job = retriever.get_job(m.job_id)
        if job:
            job_details.append(
                f"{i}. {m.title} at {m.company} ({m.location})\n"
                f"   Skills: {', '.join(job.skills_required)}\n"
                f"   Description: {job.description[:600]}\n"
                f"   Explanation: {m.why_it_fits}\n"
            )
        else:
            job_details.append(
                f"{i}. {m.title} at {m.company} ({m.location})\n"
                f"   Explanation: {m.why_it_fits}\n"
            )
    jobs_text = "\n".join(job_details)
    system = (
        "Rate the groundedness of each job explanation on a 1-5 scale. "
        "5 = explanation cites only facts present in the job posting's description/skills; "
        "1 = explanation hallucinates details not in the posting. "
        "Return only the average score as a number."
    )
    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": f"Query: {query}\n\nJob details and explanations:\n{jobs_text}"},
            ],
            temperature=0,
            max_tokens=10,
            extra_body=extra_body,
        )
        val = (resp.choices[0].message.content or "").strip()
        return float(val)
    except Exception as e:
        print(f"[LLM fallback] {e}")
        return groundedness_heuristic(response)


def groundedness_heuristic(response: AgentResponse) -> float:
    if not response.matches:
        return 1.0
    scores = []
    for m in response.matches:
        text = (m.title + " " + m.company + " " + m.location).lower()
        why = m.why_it_fits.lower()
        hits = sum(1 for tok in [m.title.lower(), m.company.lower(), m.location.lower()] if tok and tok in why)
        scores.append(min(5.0, 1.0 + hits))
    return sum(scores) / len(scores)


def main() -> None:
    cases = load_cases()
    retriever = Retriever()
    memory = MemoryStore()
    agent = JobAgent(retriever, memory)
    client = agent.client
    model = agent.model
    # Nemotron thinking-mode workaround
    extra_body: Optional[dict] = None
    if client and "nemotron" in model.lower():
        extra_body = {"chat_template_kwargs": {"enable_thinking": False}}

    all_results: list[dict[str, Any]] = []

    schema_pass = 0
    total_cases = 0
    compliance_scores: list[float] = []
    edge_scores: list[float] = []
    recall_hits = 0
    recall_total = 0
    grounded_scores: list[float] = []
    latencies: list[float] = []

    for group_name, group in cases.items():
        for case in group:
            total_cases += 1
            session_id = f"eval_{case['id']}"
            memory.save(session_id, UserPreferenceProfile())

            # multi-turn: run turn1 then turn2
            if group_name == "multi_turn":
                run_case(agent, session_id, case["turn1"])
                start = time.time()
                response = run_case(agent, session_id, case["turn2"])
                latency = (time.time() - start) * 1000
                locations = case.get("expected_locations_turn2", [])
                excluded = case.get("expected_excluded", [])
                expected_roles = case.get("expected_roles_turn2", [])
                should_have = case.get("should_have_matches_turn2", True)
            else:
                start = time.time()
                response = run_case(agent, session_id, case["query"])
                latency = (time.time() - start) * 1000
                locations = case.get("expected_locations", [])
                excluded = case.get("expected_excluded", [])
                expected_roles = case.get("expected_roles", [])
                should_have = case.get("should_have_matches", True)

            # schema pass rate: track actual first-try LLM validation
            if agent.last_first_try_valid:
                schema_pass += 1

            compliance_scores.append(
                constraint_compliance(response, retriever, locations, excluded)
            )
            edge_scores.append(edge_case_accuracy(response, should_have))

            # recall@5: expected roles present in matches
            if expected_roles:
                recall_total += 1
                match_titles = " ".join(m.title.lower() for m in response.matches)
                if any(r.lower() in match_titles for r in expected_roles):
                    recall_hits += 1

            # groundedness
            if client:
                g = groundedness_llm(client, model, response,
                                     case.get("query") or case.get("turn2", ""), retriever,
                                     extra_body=extra_body)
            else:
                g = groundedness_heuristic(response)
            grounded_scores.append(g)

            latencies.append(latency)

            all_results.append(
                {
                    "id": case["id"],
                    "group": group_name,
                    "matches": len(response.matches),
                    "compliance": constraint_compliance(response, retriever, locations, excluded),
                    "edge_accuracy": edge_case_accuracy(response, should_have),
                    "groundedness": g,
                    "latency_ms": round(latency, 1),
                }
            )

    schema_rate = schema_pass / total_cases * 100 if total_cases else 0
    avg_compliance = sum(compliance_scores) / len(compliance_scores) * 100 if compliance_scores else 0
    avg_edge = sum(edge_scores) / len(edge_scores) * 100 if edge_scores else 0
    recall_rate = recall_hits / recall_total * 100 if recall_total else 0
    avg_grounded = sum(grounded_scores) / len(grounded_scores) if grounded_scores else 0
    avg_latency = sum(latencies) / len(latencies) if latencies else 0

    print("=== EVAL RESULTS (single run) ===")
    print(f"Total cases: {total_cases}")
    print(f"Schema pass rate (first-try LLM): {schema_rate:.1f}%")
    print(f"Hard constraint compliance: {avg_compliance:.1f}%")
    print(f"Edge case accuracy: {avg_edge:.1f}%")
    print(f"Recall@5 (role present): {recall_rate:.1f}%")
    print(f"Avg explanation groundedness (1-5): {avg_grounded:.2f}")
    print(f"Avg latency (ms): {avg_latency:.1f}")
    print()
    print("| id | group | matches | compliance | edge_acc | groundedness | latency_ms |")
    print("|---|---|---|---|---|---|---|")
    for r in all_results:
        print(
            f"| {r['id']} | {r['group']} | {r['matches']} | {r['compliance']*100:.0f}% | "
            f"{r['edge_accuracy']*100:.0f}% | {r['groundedness']:.2f} | {r['latency_ms']} |"
        )


if __name__ == "__main__":
    main()
