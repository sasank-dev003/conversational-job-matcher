from __future__ import annotations

import json
import os
import re
import time
from typing import List, Optional, Tuple

from openai import OpenAI

from .schemas import (
    AgentResponse,
    JobMatch,
    JobPosting,
    UserPreferenceProfile,
)
from .memory import MemoryStore
from .retriever import Retriever


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "update_preferences",
            "description": "Merge newly mentioned candidate preferences (roles, skills, locations, exclusions, salary, experience level) into the persisted profile.",
            "parameters": {
                "type": "object",
                "properties": {
                    "target_roles": {"type": "array", "items": {"type": "string"}},
                    "skills": {"type": "array", "items": {"type": "string"}},
                    "preferred_locations": {"type": "array", "items": {"type": "string"}},
                    "excluded_keywords": {"type": "array", "items": {"type": "string"}},
                    "min_compensation": {"type": ["integer", "null"]},
                    "experience_level": {
                        "type": ["string", "null"],
                        "enum": ["intern", "entry", "mid", "senior", None],
                    },
                    "notes": {"type": "array", "items": {"type": "string"}},
                },
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_jobs",
            "description": "Search for jobs matching the user's request using the saved preference profile.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Search query combining user intent with saved role/skill preferences.",
                    },
                    "top_k": {"type": "integer", "default": 5},
                },
                "required": ["query"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_job_details",
            "description": "Fetch the full details of a specific job by its job_id.",
            "parameters": {
                "type": "object",
                "properties": {
                    "job_id": {"type": "string"},
                },
                "required": ["job_id"],
                "additionalProperties": False,
            },
        },
    },
]


SYSTEM_PROMPT = """You are a career agent. You help users find jobs using three tools:
- update_preferences: save the user's stated preferences (roles, skills, locations, excluded keywords, compensation, experience level, notes).
- search_jobs: retrieve matching jobs given a query and the user's saved profile.
- get_job_details: fetch full details for a specific job_id.

Always call update_preferences when the user states or changes a preference. Then call search_jobs to find matches. If the user asks about a specific job by ID, call get_job_details.
After tool results come back, produce a final AgentResponse JSON with grounded explanations that cite actual details from the job postings.
"""


AGENT_RESPONSE_PROMPT = """You are a career agent producing an explainable job-match response.

User message: {user_message}
Saved profile: {profile_summary}
Retrieved jobs (with full details):
{jobs_text}

Requirements:
1. assistant_message: a concise, helpful response to the user.
2. updated_profile_summary: one line summarizing the current saved profile.
3. matches: list of up to 5 JobMatch objects. For each:
   - match_score: 0-100 integer based on how well the job fits the profile.
   - why_it_fits: 1-2 sentences citing SPECIFIC skills/requirements from the job posting that match the user's profile. Do NOT hallucinate skills not in the posting.
   - potential_gaps: honest missing skills or trade-offs (from the posting, not invented).
4. follow_up_question: a clarifying question, or null.

Return ONLY valid JSON matching the AgentResponse schema. No markdown fences.
"""


class JobAgent:
    def __init__(
        self,
        retriever: Retriever,
        memory: MemoryStore,
        model: str | None = None,
        base_url: str | None = None,
        api_key: Optional[str] = None,
    ):
        self.retriever = retriever
        self.memory = memory

        # Auto-detect API key and match base_url + model defaults
        api_key = api_key or os.getenv("NVIDIA_API_KEY") or os.getenv("GEMINI_API_KEY") or os.getenv("GROQ_API_KEY") or os.getenv("OPENAI_API_KEY")

        if model is None:
            if os.getenv("NVIDIA_API_KEY"):
                model = "nvidia/nemotron-3.5-lightning-30b-a3b"
            elif os.getenv("GEMINI_API_KEY"):
                model = "gemini-1.5-flash"
            elif os.getenv("GROQ_API_KEY"):
                model = "llama-3.1-8b-instant"
            elif os.getenv("OPENAI_API_KEY"):
                model = "gpt-4o-mini"
            else:
                model = "nvidia/nemotron-3.5-lightning-30b-a3b"

        if base_url is None:
            if os.getenv("NVIDIA_API_KEY"):
                base_url = "https://integrate.api.nvidia.com/v1"
            elif os.getenv("GEMINI_API_KEY"):
                base_url = "https://generativelanguage.googleapis.com/v1beta/openai/"
            elif os.getenv("GROQ_API_KEY"):
                base_url = "https://api.groq.com/openai/v1"
            elif os.getenv("OPENAI_API_KEY"):
                base_url = "https://api.openai.com/v1"
            else:
                base_url = "https://integrate.api.nvidia.com/v1"

        self.model = model
        self.api_key = api_key
        self.base_url = base_url

        # Nemotron spends token budget on internal reasoning; disable it
        self._extra_body: Optional[dict] = None
        if self.api_key and "nemotron" in self.model.lower():
            self._extra_body = {"chat_template_kwargs": {"enable_thinking": False}}

        self._client: Optional[OpenAI] = None
        if self.api_key:
            try:
                self._client = OpenAI(base_url=self.base_url, api_key=self.api_key)
            except Exception as e:
                print(f"[LLM init error] {e}")
                self._client = None
        self.last_first_try_valid: bool = False

    @property
    def client(self) -> Optional[OpenAI]:
        return self._client

    # ---------------- public API ----------------

    def update_preferences(
        self,
        session_id: str,
        updates: UserPreferenceProfile,
        replace_fields: Optional[List[str]] = None,
    ) -> UserPreferenceProfile:
        return self.memory.update(session_id, updates, replace_fields)

    def chat(self, session_id: str, user_message: str) -> AgentResponse:
        profile = self.memory.load(session_id)
        first_try_valid = False

        if self.client:
            return self._chat_with_llm(session_id, user_message, profile)
        return self._chat_offline(session_id, user_message, profile)

    # ---------------- LLM path ----------------

    def _chat_with_llm(
        self, session_id: str, user_message: str, profile: UserPreferenceProfile
    ) -> AgentResponse:
        m = user_message.lower()

        # Detect location-replacement intent for the update_preferences tool call
        replace_fields: Optional[List[str]] = None
        replacement_triggers = ["only ", "switch to", "change to", "relocate to", "move to"]
        for city in ["bengaluru", "bangalore", "gurugram", "gurgaon", "hyderabad",
                     "pune", "chennai", "mumbai", "delhi", "noida", "remote",
                     "united states", "usa", "uk", "london", "germany", "berlin",
                     "canada", "toronto"]:
            if any(f"{t}{city}" in m for t in replacement_triggers):
                replace_fields = ["preferred_locations"]
                break

        # Short location-only message (e.g., "US?", "Bangalore", "remote")
        if self._location_only_intent(user_message):
            replace_fields = ["preferred_locations"]

        # Detect "anywhere / where else / any location" -> clear location constraints
        anywhere_triggers = [
            "where else", "anywhere else", "other locations", "any location",
            "anywhere", "no location", "without location",
        ]
        clear_locations = any(t in m for t in anywhere_triggers)

        # Step 1: LLM decides tool calls
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ]

        try:
            resp = self.client.chat.completions.create( # type: ignore
                model=self.model,
                messages=messages, # type: ignore
                tools=TOOLS,    # type: ignore
                tool_choice="required",
                temperature=0,
                max_tokens=500,
                extra_body=self._extra_body,
            )
        except Exception as e:
            print(f"[LLM fallback] {e}")
            return self._chat_offline(session_id, user_message, profile)

        # Step 2: Execute tool calls
        tool_calls = resp.choices[0].message.tool_calls or []
        tool_results: list[dict] = []
        for tc in tool_calls:
            name = tc.function.name          # type: ignore
            try:
                args = json.loads(tc.function.arguments or "{}")         # type: ignore
            except json.JSONDecodeError:
                args = {}

            if name == "update_preferences":
                updates = UserPreferenceProfile(**{
                    k: v for k, v in args.items()
                    if k in ("target_roles", "skills", "preferred_locations",
                             "excluded_keywords", "min_compensation",
                             "experience_level", "notes")
                })
                profile = self.update_preferences(
                    session_id, updates, replace_fields=replace_fields
                )
                tool_results.append({"tool": name, "status": "ok", "profile_summary": self._profile_summary(profile)})
            elif name == "search_jobs":
                query = args.get("query", user_message)
                full_query = self._build_search_query(query, profile)
                results = self.retriever.search(full_query, profile, top_k=args.get("top_k", 5))
                tool_results.append({
                    "tool": name,
                    "status": "ok",
                    "jobs": [
                        {
                            "job_id": j.job_id,
                            "title": j.title,
                            "company": j.company,
                            "location": j.location,
                            "is_remote": j.is_remote,
                            "experience_level": j.experience_level,
                            "skills_required": j.skills_required,
                            "compensation": j.compensation,
                            "description": j.description,
                        }
                        for j, _ in results
                    ],
                })
            elif name == "get_job_details":
                job = self.retriever.get_job(args.get("job_id", ""))
                tool_results.append({
                    "tool": name,
                    "status": "ok",
                    "job": job.model_dump() if job else None,
                })
            else:
                tool_results.append({"tool": name, "status": "error", "error": "unknown tool"})

        if clear_locations:
            profile.preferred_locations = []

        # Step 3: LLM produces final AgentResponse
        messages.append(resp.choices[0].message)             # type: ignore
        messages.append({
            "role": "tool",
            "tool_call_id": tool_calls[0].id if tool_calls else "call_0",
            "content": json.dumps(tool_results),
        })
        messages.append({
            "role": "user",
            "content": AGENT_RESPONSE_PROMPT.format(
                user_message=user_message,
                profile_summary=self._profile_summary(profile),
                jobs_text=json.dumps(tool_results, indent=2),
            ),
        })

        try:
            resp2 = self.client.chat.completions.create(         # type: ignore
                model=self.model,
                messages=messages,               # type: ignore
                response_format={"type": "json_object"},
                temperature=0,
                max_tokens=1000,
                extra_body=self._extra_body,
            )
            content = (resp2.choices[0].message.content or "").strip()
            data = self._parse_json(content)
            response = AgentResponse.model_validate(data)
            first_try_valid = True
        except Exception as e:
            print(f"[LLM fallback] {e}")
            # Fallback: build from tool results directly
            response = self._build_response_from_tools(tool_results, profile, user_message)

        self.last_first_try_valid = first_try_valid          # type: ignore
        return response

    # ---------------- offline fallback ----------------

    def _chat_offline(
        self, session_id: str, user_message: str, profile: UserPreferenceProfile
    ) -> AgentResponse:
        m = user_message.lower()

        # Detect location-replacement intent ("only X", "switch to X",
        # "change to X", "relocate to X", "move to X")
        replace_fields: Optional[List[str]] = None
        replacement_triggers = ["only ", "switch to", "change to", "relocate to", "move to"]
        for city in ["bengaluru", "bangalore", "gurugram", "gurgaon", "hyderabad",
                     "pune", "chennai", "mumbai", "delhi", "noida", "remote",
                     "united states", "usa", "uk", "london", "germany", "berlin",
                     "canada", "toronto"]:
            if any(f"{t}{city}" in m for t in replacement_triggers):
                replace_fields = ["preferred_locations"]
                break

        # Short location-only message (e.g., "US?", "Bangalore", "remote")
        if self._location_only_intent(user_message):
            replace_fields = ["preferred_locations"]

        # Detect "anywhere / anywhere else / where else / any location"
        # -> clear location constraints so we search without location filter
        anywhere_triggers = [
            "where else", "anywhere else", "other locations", "any location",
            "anywhere", "not specified", "no location", "without location",
        ]
        clear_locations = any(t in m for t in anywhere_triggers)

        updates = self._heuristic_extract(user_message)
        if updates.model_dump(exclude_none=True):
            profile = self.update_preferences(
                session_id, updates, replace_fields=replace_fields
            )

        if clear_locations:
            profile.preferred_locations = []

        full_query = self._build_search_query(user_message, profile)
        results = self.retriever.search(full_query, profile, top_k=5)

        matches = [
            self._build_match(j, profile, sim)
            for j, sim in results
            if int(min(100, max(0, sim * 100))) >= 25
        ]
        summary = self._profile_summary(profile)

        # Helpful prompt when no preferences set and no matches found
        if not matches and not any([
            profile.target_roles, profile.skills,
            profile.preferred_locations, profile.excluded_keywords,
            profile.min_compensation, profile.experience_level,
        ]):
            message = (
                "I'd be happy to help you find jobs! Tell me what kind of role, "
                "skills, or location you're looking for (e.g., \"data analyst in "
                "Bengaluru\" or \"remote software engineer\")."
            )
        else:
            message = self._compose_message(user_message, matches, profile)

        self.last_first_try_valid = False
        return AgentResponse(
            assistant_message=message,
            updated_profile_summary=summary,
            matches=matches,
            follow_up_question=self._follow_up(profile, matches),
        )

    # ---------------- helpers ----------------

    def _location_only_intent(self, message: str) -> bool:
        """Detect if the message is essentially just a location name (e.g., "US?", "Bangalore", "remote")."""
        m = message.lower().strip()
        words = m.split()
        # Only very short messages (1-2 words) qualify as location-only
        if len(words) > 2:
            return False
        # Don't treat messages with exclusion keywords as location-only
        if any(t in m for t in ["no ", "not ", "exclude ", "without ", "only "]):
            return False
        location_words = [
            "bengaluru", "bangalore", "gurugram", "gurgaon", "hyderabad",
            "pune", "chennai", "mumbai", "delhi", "noida", "remote",
            "united states", "usa", "us", "uk", "london", "germany", "berlin",
            "canada", "toronto",
        ]
        return any(loc in m for loc in location_words)

    def _build_search_query(
        self, user_message: str, profile: UserPreferenceProfile
    ) -> str:
        parts = []
        if profile.target_roles:
            parts.append(" ".join(profile.target_roles))
        if profile.skills:
            parts.append(" ".join(profile.skills))
        parts.append(user_message)
        return " ".join(parts)

    def _build_match(
        self, job: JobPosting, profile: UserPreferenceProfile, sim: float
    ) -> JobMatch:
        score = int(min(100, max(0, sim * 100)))
        matched_skills = self._match_skills(profile.skills, job)
        missing_skills = [s for s in job.skills_required if s.lower() not in {m.lower() for m in matched_skills}][:4]

        if matched_skills:
            why = (
                f"{job.title} at {job.company} aligns with your skills: "
                + ", ".join(matched_skills)
                + f". Located in {job.location}."
            )
        else:
            why = (
                f"{job.title} at {job.company} in {job.location} matches your search. "
                "No direct skill overlap was found from your stated preferences."
            )

        gaps = []
        if missing_skills:
            gaps.append(f"Missing or unconfirmed skills: {', '.join(missing_skills)}")
        if profile.excluded_keywords:
            gaps.append("Review against your excluded keywords before applying.")
        if profile.preferred_locations and job.location not in profile.preferred_locations and not job.is_remote:
            gaps.append(f"Location {job.location} is outside your preferred locations.")

        return JobMatch(
            job_id=job.job_id,
            title=job.title,
            company=job.company,
            location=job.location,
            match_score=score,
            why_it_fits=why,
            potential_gaps=gaps,
        )

    @staticmethod
    def _match_skills(profile_skills: List[str], job: JobPosting) -> List[str]:
        """Case-insensitive word-boundary match across skills_required and description."""
        text = (job.to_search_text()).lower()
        matched = []
        for skill in profile_skills:
            if re.search(rf"\b{re.escape(skill.lower())}\b", text):
                matched.append(skill)
        return matched

    def _build_response_from_tools(
        self, tool_results: list[dict], profile: UserPreferenceProfile, user_message: str
    ) -> AgentResponse:
        jobs: list[JobPosting] = []
        for tr in tool_results:
            if tr.get("tool") == "search_jobs":
                for jd in tr.get("jobs", []):
                    jobs.append(JobPosting.model_validate(jd))
            elif tr.get("tool") == "get_job_details" and tr.get("job"):
                jobs.append(JobPosting.model_validate(tr["job"]))

        matches = [self._build_match(j, profile, 1.0) for j in jobs[:5]]
        summary = self._profile_summary(profile)

        # Helpful prompt when no preferences set and no matches found
        if not matches and not any([
            profile.target_roles, profile.skills,
            profile.preferred_locations, profile.excluded_keywords,
            profile.min_compensation, profile.experience_level,
        ]):
            message = (
                "I'd be happy to help you find jobs! Tell me what kind of role, "
                "skills, or location you're looking for (e.g., \"data analyst in "
                "Bengaluru\" or \"remote software engineer\")."
            )
        else:
            message = self._compose_message(user_message, matches, profile)

        return AgentResponse(
            assistant_message=message,
            updated_profile_summary=summary,
            matches=matches,
            follow_up_question=self._follow_up(profile, matches),
        )

    def _parse_json(self, content: str) -> dict:
        content = content.strip()
        # Strip markdown fences
        content = re.sub(r"^```(?:json)?\s*", "", content)
        content = re.sub(r"\s*```$", "", content)
        return json.loads(content)

    def _heuristic_extract(self, message: str) -> UserPreferenceProfile:
        m = message.lower()
        updates = UserPreferenceProfile()

        negated_locs = set()
        for city in ["bengaluru", "bangalore", "gurugram", "gurgaon", "hyderabad",
                     "pune", "chennai", "mumbai", "delhi", "noida", "remote",
                     "united states", "usa", "us", "uk", "london", "germany", "berlin",
                     "canada", "toronto"]:
            if any(f"{neg} {city}" in m for neg in ["no", "not", "exclude", "without"]):
                negated_locs.add(city)
        for city in ["Bengaluru", "Bangalore", "Gurugram", "Gurgaon", "Hyderabad",
                     "Pune", "Chennai", "Mumbai", "Delhi", "Noida", "Remote",
                     "United States", "Usa", "Us", "Uk", "London", "Germany", "Berlin",
                     "Canada", "Toronto"]:
            key = city.lower()
            if key in negated_locs:
                updates.excluded_keywords.append(key)
            elif key in m:
                updates.preferred_locations.append(city)

        for fantasy in ["mars", "jupiter", "moon", "middle earth", "narnia"]:
            if fantasy in m:
                updates.preferred_locations.append(fantasy.title())

        for kw in ["php", "java", "unpaid", "service-based", "cobol", "sales"]:
            if f"no {kw}" in m or f"not {kw}" in m or f"exclude {kw}" in m:
                updates.excluded_keywords.append(kw)

        for lvl in ["intern", "entry", "mid", "senior"]:
            if lvl in m:
                updates.experience_level = lvl  # type: ignore
                break

        for role in [
            "backend engineer", "ai engineer", "project manager",
            "web developer", "data analyst", "marketing", "software engineer",
            "machine learning engineer", "ml engineer", "data scientist",
            "data engineer", "software developer", "sde", "frontend developer",
            "backend developer", "full stack developer", "fullstack developer",
            "devops engineer", "qa engineer", "test engineer", "ux designer",
            "ui designer", "product manager", "hr", "human resources",
            "accountant", "accounting", "nurse", "nursing", "teacher",
            "teaching", "sales", "customer service", "administrative",
            "assistant", "receptionist", "driver", "warehouse",
            "construction", "electrician", "plumber", "mechanic", "chef",
            "cook", "waiter", "waitress", "bartender", "retail", "cashier",
            "stock", "security", "guard", "cleaner", "janitor", "secretary",
            "paralegal", "lawyer", "attorney", "real estate", "pharmacist",
            "dentist", "doctor", "physician", "therapist", "counselor",
            "social worker", "veterinarian", "pilot", "flight attendant",
            "journalist", "writer", "editor", "photographer", "videographer",
            "artist", "musician", "actor", "director", "producer", "coach",
            "trainer", "instructor", "professor", "librarian", "archivist",
            "curator", "researcher", "analyst", "consultant", "specialist",
            "coordinator", "supervisor", "director", "manager", "executive",
            "vp", "president", "ceo", "cto", "cfo", "coo", "founder",
            "entrepreneur", "freelancer", "contractor", "consultant",
            "intern", "apprentice", "trainee",
        ]:
            if role in m:
                updates.target_roles.append(role)

        for sk in [
            "python", "fastapi", "pytorch", "javascript", "react", "sql",
            "aws", "docker", "kubernetes", "machine learning", "ml",
            "data analytics", "data science", "ai", "artificial intelligence",
            "sde", "software development engineer", "java", "c++", "go",
            "ruby", "php", "node.js", "nodejs", "html", "css", "django",
            "flask", "spark", "hadoop", "tableau", "power bi", "excel",
            "git", "github", "linux", "azure", "gcp", "google cloud",
        ]:
            if sk in m:
                updates.skills.append(sk)

        return updates

    def _extract_job_id(self, message: str) -> Optional[str]:
        m = re.search(r"\b(job_?\s*)?([A-Za-z0-9_-]+)\b", message, re.IGNORECASE)
        if not m:
            return None
        raw = m.group(2)
        # normalize to job_<n> if it's a bare number
        if raw.isdigit():
            return f"job_{raw}"
        if not raw.startswith("job_"):
            return f"job_{raw}"
        return raw

    def _profile_summary(self, profile: UserPreferenceProfile) -> str:
        parts = []
        if profile.target_roles:
            parts.append(f"roles: {', '.join(profile.target_roles)}")
        if profile.skills:
            parts.append(f"skills: {', '.join(profile.skills)}")
        if profile.preferred_locations:
            parts.append(f"locations: {', '.join(profile.preferred_locations)}")
        if profile.excluded_keywords:
            parts.append(f"exclusions: {', '.join(profile.excluded_keywords)}")
        if profile.min_compensation is not None:
            parts.append(f"min comp: {profile.min_compensation}")
        if profile.experience_level:
            parts.append(f"level: {profile.experience_level}")
        return "; ".join(parts) if parts else "no preferences set yet"

    def _compose_message(
        self, query: str, matches: List[JobMatch], profile: UserPreferenceProfile
    ) -> str:
        if not matches:
            return (
                "I couldn't find any jobs matching your constraints. "
                "Try relaxing your location or exclusion filters, or tell me more about the role you want."
            )
        lines = [f"Here are {len(matches)} roles that fit your preferences:"]
        for i, m in enumerate(matches, 1):
            lines.append(
                f"{i}. {m.title} at {m.company} ({m.location}) — match {m.match_score}/100: {m.why_it_fits}"
            )
            if m.potential_gaps:
                lines.append(f"   Gaps: {'; '.join(m.potential_gaps)}")
        return "\n".join(lines)

    def _follow_up(self, profile: UserPreferenceProfile, matches: List[JobMatch]) -> Optional[str]:
        if not matches:
            return "Would you like to broaden your search criteria?"
        if not profile.preferred_locations:
            return "Do you have a preferred location or remote requirement?"
        return "Would you like more details on any of these roles?"
