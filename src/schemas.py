from typing import List, Literal, Optional
from pydantic import BaseModel, Field


class UserPreferenceProfile(BaseModel):
    target_roles: List[str] = Field(default_factory=list)
    skills: List[str] = Field(default_factory=list)
    preferred_locations: List[str] = Field(default_factory=list)
    excluded_keywords: List[str] = Field(default_factory=list)
    min_compensation: Optional[int] = None
    experience_level: Optional[Literal["intern", "entry", "mid", "senior"]] = None
    notes: List[str] = Field(default_factory=list)

    def merge(
        self,
        updates: "UserPreferenceProfile",
        replace_fields: Optional[List[str]] = None,
    ) -> "UserPreferenceProfile":
        merged = UserPreferenceProfile.model_validate(self.model_dump())
        replace_fields = replace_fields or []

        # List fields
        list_fields = [
            "target_roles",
            "skills",
            "preferred_locations",
            "notes",
            "excluded_keywords",
        ]
        for field in list_fields:
            if field in replace_fields:
                cur = set(getattr(updates, field))
            else:
                cur = set(getattr(merged, field))
                cur.update(getattr(updates, field))
            setattr(merged, field, sorted(cur))

        # Scalar fields: updates override
        if updates.min_compensation is not None:
            merged.min_compensation = updates.min_compensation
        if updates.experience_level is not None:
            merged.experience_level = updates.experience_level

        # Conflict resolution: drop roles/skills that are now excluded
        excluded = set(k.lower() for k in merged.excluded_keywords)
        merged.target_roles = [r for r in merged.target_roles if r.lower() not in excluded]
        merged.skills = [s for s in merged.skills if s.lower() not in excluded]

        return merged


class JobPosting(BaseModel):
    job_id: str
    title: str
    company: str
    location: str
    is_remote: bool
    experience_level: str
    skills_required: List[str] = Field(default_factory=list)
    compensation: Optional[str] = None
    description: str = ""

    def to_search_text(self) -> str:
        parts = [self.title, self.company, self.location]
        parts.extend(self.skills_required)
        parts.append(self.description)
        return " ".join(parts)


class JobMatch(BaseModel):
    job_id: str
    title: str
    company: str
    location: str
    match_score: int = Field(ge=0, le=100)
    why_it_fits: str
    potential_gaps: List[str] = Field(default_factory=list)


class AgentResponse(BaseModel):
    assistant_message: str
    updated_profile_summary: str
    matches: List[JobMatch]
    follow_up_question: Optional[str] = None
