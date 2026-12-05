# onversational-job-matcher + Eval Harness

A conversational AI career agent that learns a candidate's evolving preferences across multi-turn chats, performs hybrid semantic + metadata search over real job postings, and returns **strictly validated, explainable job recommendations** — backed by an automated evaluation harness.



---

## What It Does

| Capability | How It Works |
|------------|--------------|
| **Multi-turn preference learning** | Remembers what you tell it (roles, skills, locations, salary, experience level, exclusions) across turns using SQLite persistence |
| **Hybrid job search** | Stage-1 hard metadata filter (location, remote, excluded keywords, experience level) + Stage-2 semantic ranking (TF-IDF or sentence-transformers cosine similarity) |
| **Explainable recommendations** | Every match includes a `why_it_fits` explanation citing specific skills/details from the job posting, plus honest `potential_gaps` |
| **Strict validation** | All agent responses validated against Pydantic v2 schemas (`JobMatch`, `AgentResponse`) before being returned |
| **Tool-using agent** | Three tools: `update_preferences`, `search_jobs`, `get_job_details` — invoked via real OpenAI-compatible tool calling |
| **Evaluation harness** | 15 synthetic cases measuring schema pass rate, constraint compliance, edge-case accuracy, Recall@5, groundedness, and latency |

---

## How It Works

```
User → FastAPI / CLI → Agent Orchestrator → [update_preferences → search_jobs → get_job_details]
                                          │
                                          ▼
                              ┌─────────────────────────────────────┐
                              │  Two-Stage Retriever                │
                              │  1. Metadata hard-filter             │
                              │  2. Semantic cosine top-K search     │
                              └─────────────────────────────────────┘
                                          │
                                          ▼
                              ┌─────────────────────────────────────┐
                              │  SQLite preference memory           │
                              │  (persisted per session_id)         │
                              └─────────────────────────────────────┘
```

1. **`update_preferences`** — Parses user constraints from chat, merges them into a persisted `UserPreferenceProfile` (SQLite), supports location replacement ("only Bengaluru") and exclusion handling
2. **`search_jobs`** — Filters out jobs violating hard constraints, then ranks survivors by cosine similarity between the query embedding and job embeddings
3. **`get_job_details`** — Returns the full posting record for deep-dive follow-ups

---

## Repository Structure

```
explainable-job-agent/
├── data/
│   ├── raw_jobs.csv            # source postings (853 rows)
│   ├── jobs_clean.jsonl        # normalized JobPosting records (844 jobs)
│   ├── embeddings.npy          # vector index (TF-IDF or sentence-transformers)
│   └── vectorizer.pkl          # persisted TF-IDF vectorizer
├── evals/
│   ├── test_cases.json         # 15 synthetic scenarios (5 single-turn, 5 multi-turn, 5 edge)
│   └── eval.py                 # automated eval runner
├── scripts/
│   └── build_index.py          # CSV → jsonl + embeddings indexer
├── src/
│   ├── __init__.py
│   ├── api.py                  # FastAPI: /chat, /profile, /health
│   ├── agent.py                # LLM agent loop + 3 tools (tool-calling)
│   ├── cli.py                  # interactive terminal demo
│   ├── memory.py               # SQLite preference persistence (thread-safe)
│   ├── retriever.py            # metadata filter + cosine top-K search
│   └── schemas.py              # Pydantic v2 models
├── .env.example                # API key template
├── .gitignore                  # excludes __pycache__, .env, preferences.db
├── requirements.txt
└── README.md
```

---

## Quickstart

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Build the job index (run once)

```bash
python scripts/build_index.py
```

This cleans `data/raw_jobs.csv` into `data/jobs_clean.jsonl` (844 jobs), extracts skills/experience/compensation from the `model_response` JSON, parses location/remote using word-boundary regex, drops rows with descriptions under 100 chars, and builds the embedding index.

### 3. Set your API key

Copy the example and edit it:

```bash
# Windows CMD
copy .env.example .env
# then edit .env and add: NVIDIA_API_KEY=your_key_here

# PowerShell
Copy-Item .env.example .env
# then edit .env
```

Supported LLM providers (auto-detected by key):
- `NVIDIA_API_KEY` → `https://integrate.api.nvidia.com/v1` → `nvidia/nemotron-3.5-lightning-30b-a3b`
- `GEMINI_API_KEY` → Google Generative Language API → `gemini-1.5-flash`
- `GROQ_API_KEY` → `https://api.groq.com/openai/v1` → `llama-3.1-8b-instant`
- `OPENAI_API_KEY` → `https://api.openai.com/v1` → `gpt-4o-mini`

Override defaults with `LLM_MODEL` and `LLM_BASE_URL` env vars if needed.

### 4. Run the CLI demo (offline-friendly)

```bash
python src/cli.py
```

Type your preferences and job queries. Type `exit` or `quit` to quit.

**Example conversation:**
```
You: my preferences are machine learning and data analytics
Agent: Here are 3 roles that fit your preferences:
  1. Manager, Data Analytics at Montblanc (Not specified) — match 44/100
     Gaps: Missing or unconfirmed skills: Experience with data analytics...
Profile: skills: data analytics, machine learning

You: yeah bengaluru
Agent: I couldn't find any jobs matching your constraints. Try relaxing your...
Profile: skills: data analytics, machine learning; locations: Bengaluru

You: so where else jobs are available
Agent: Here are 2 roles that fit your preferences:
  ...
Profile: skills: ai, data analytics, machine learning

You: US?
Agent: ... (location switched to US)

You: also are there any SDE roles
Agent: ... (SDE roles added)
Profile: roles: sde; skills: ai, data analytics, machine learning, sde; locations: Us
```

Without an API key, the agent falls back to deterministic heuristic extraction and works fully offline.

### 5. Run the FastAPI server

```bash
uvicorn src.api:app --reload
```

Then open http://localhost:8000/docs for the interactive Swagger UI.

**Endpoints:**
- `GET /health` — server status + jobs loaded count
- `POST /chat` — send `{"session_id": "...", "message": "..."}`, get back matches + profile
- `GET /profile/{session_id}` — view persisted preferences
- `POST /profile/{session_id}` — manually update preferences

---

## Evaluation Harness

`evals/eval.py` runs **15 synthetic cases** (5 single-turn, 5 multi-turn constraint updates, 5 edge/negative) and reports 5 metrics:

```bash
python evals/eval.py
```

### Sample results (offline, TF-IDF embeddings)

| Metric | Result |
|--------|--------|
| Schema Pass Rate | 100% |
| Hard Constraint Compliance | 100% |
| Edge Case Accuracy | 86.7% |
| Recall@5 | 100% |
| Avg Explanation Groundedness | 3.0/5 |
| Avg Latency | ~12ms |

Case coverage:
- **Single-turn (5):** Direct role + location queries
- **Multi-turn (5):** User adds hard constraints in Turn 2 (e.g., "only remote, no USA")
- **Edge (5):** Impossible locations ("Mars"), contradictory constraints, roles not in dataset, negative exclusions ("no unpaid"), broad queries

---

## Data Notes

- Source: `data/raw_jobs.csv` (853 rows) — mixed retail/sales/tech roles without normalized location or remote fields
- `scripts/build_index.py`:
  - Parses `model_response` JSON for skills, experience, compensation
  - Extracts location/remote using word-boundary regex (avoids false positives like "usage" matching "usa")
  - Drops rows with descriptions under 100 chars
  - Normalizes experience levels to `intern`/`entry`/`mid`/`senior`
  - Builds `data/jobs_clean.jsonl` + `data/embeddings.npy` + `data/vectorizer.pkl`

---