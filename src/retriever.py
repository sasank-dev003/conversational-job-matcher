from __future__ import annotations

import os
import pickle
from typing import Any, List, Optional, Tuple, cast

import numpy as np

from .schemas import JobPosting, UserPreferenceProfile


EXPERIENCE_BUCKETS = ["intern", "entry", "mid", "senior"]
SIMILARITY_THRESHOLD = 0.25


class Retriever:
    def __init__(
        self,
        jobs_path: str = "data/jobs_clean.jsonl",
        embeddings_path: str = "data/embeddings.npy",
        vectorizer_path: str = "data/vectorizer.pkl",
    ):
        self.jobs_path = jobs_path
        self.embeddings_path = embeddings_path
        self.vectorizer_path = vectorizer_path
        self.method_path = os.path.splitext(embeddings_path)[0] + "_method.txt"
        self.jobs: List[JobPosting] = []
        self.job_index: dict = {}
        self.embeddings: Optional[np.ndarray] = None
        self._embedder: Optional[Any] = None
        self._vectorizer: Optional[Any] = None
        self._embedding_method: Optional[str] = None
        self._load_jobs()
        self._load_or_build_embeddings()

    def _load_jobs(self) -> None:
        if not os.path.exists(self.jobs_path):
            return
        with open(self.jobs_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                self.jobs.append(JobPosting.model_validate_json(line))
        self.job_index = {j.job_id: j for j in self.jobs}

    def _load_or_build_embeddings(self) -> None:
        if os.path.exists(self.embeddings_path):
            try:
                loaded = np.load(self.embeddings_path)
                loaded_arr = cast(np.ndarray, loaded)
                if loaded_arr.shape[0] != len(self.jobs):
                    self.embeddings = None
                else:
                    self.embeddings = loaded_arr
                    # load persisted embedding method
                    if os.path.exists(self.method_path):
                        try:
                            with open(self.method_path, "r", encoding="utf-8") as f:
                                self._embedding_method = f.read().strip()
                        except Exception:
                            self._embedding_method = None
                    if os.path.exists(self.vectorizer_path):
                        with open(self.vectorizer_path, "rb") as f:
                            self._vectorizer = pickle.load(f)
                    return
            except Exception:
                self.embeddings = None
        self._build_embeddings()

    def _build_embeddings(self) -> None:
        texts = [j.to_search_text() for j in self.jobs]
        self.embeddings, self._vectorizer, self._embedding_method = self._embed_texts(texts)
        if self.embeddings_path:
            os.makedirs(os.path.dirname(self.embeddings_path) or ".", exist_ok=True)
            np.save(self.embeddings_path, self.embeddings)
            # persist embedding method so query time uses the same one
            try:
                with open(self.method_path, "w", encoding="utf-8") as f:
                    f.write(self._embedding_method or "tfidf")
            except Exception:
                pass
            if self._vectorizer is not None:
                with open(self.vectorizer_path, "wb") as f:
                    pickle.dump(self._vectorizer, f)

    def _embed_texts(self, texts: List[str]) -> Tuple[np.ndarray, object, str]:
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore

            if self._embedder is None:
                self._embedder = SentenceTransformer("all-MiniLM-L6-v2")
            emb = self._embedder.encode(texts, convert_to_numpy=True, show_progress_bar=False)
            return np.asarray(emb, dtype=np.float32), self._embedder, "sentence_transformers"
        except Exception:
            pass
        from sklearn.feature_extraction.text import TfidfVectorizer  # type: ignore

        vectorizer = TfidfVectorizer(max_features=2048, stop_words="english")
        mat = vectorizer.fit_transform(texts)
        if hasattr(mat, "toarray"):
            mat = cast(Any, mat).toarray()
        return np.asarray(mat, dtype=np.float32), vectorizer, "tfidf"

    def _embed_query(self, text: str) -> np.ndarray:
        method = self._embedding_method or "tfidf"
        if method == "sentence_transformers":
            try:
                from sentence_transformers import SentenceTransformer  # type: ignore

                if self._embedder is None:
                    self._embedder = SentenceTransformer("all-MiniLM-L6-v2")
                emb = self._embedder.encode([text], convert_to_numpy=True, show_progress_bar=False)
                return np.asarray(emb, dtype=np.float32)[0]
            except Exception:
                pass
        # TF-IDF fallback (or sentence_transformers unavailable)
        from sklearn.feature_extraction.text import TfidfVectorizer

        if self._vectorizer is None:
            self._vectorizer = TfidfVectorizer(max_features=2048, stop_words="english")
            self._vectorizer.fit([text])
        mat = cast(Any, self._vectorizer).transform([text])
        if hasattr(mat, "toarray"):
            mat = cast(Any, mat).toarray()
        return np.asarray(mat, dtype=np.float32)[0]

    def _metadata_filter(
        self,
        locations: Optional[List[str]] = None,
        excluded_keywords: Optional[List[str]] = None,
        experience_level: Optional[str] = None,
        min_compensation: Optional[int] = None,
    ) -> List[int]:
        locations_l = [l.lower() for l in (locations or [])]
        excluded_l = [e.lower() for e in (excluded_keywords or [])]
        exp_l = (experience_level or "").lower()
        comp = min_compensation

        kept: List[int] = []
        for idx, job in enumerate(self.jobs):
            text = (job.title + " " + job.company + " " + job.description + " " + job.location).lower()

            # excluded keywords hard drop (check title, company, description, location)
            if any(exc and exc in text for exc in excluded_l):
                continue

            # experience level filter: normalize to buckets
            if exp_l:
                job_exp_l = job.experience_level.lower()
                if exp_l not in job_exp_l:
                    # bucket-level check
                    if not self._exp_bucket_matches(job_exp_l, exp_l):
                        continue

            # minimum compensation filter
            if comp is not None and job.compensation:
                comp_text = job.compensation.lower()
                # crude numeric extraction
                import re
                nums = [int(n) for n in re.findall(r"(\d+)", comp_text) if int(n) > 1000]
                if nums and max(nums) < comp:
                    continue

            # location filter
            if locations_l:
                loc_l = job.location.lower()
                is_remote_match = job.is_remote and any("remote" in l for l in locations_l)
                loc_match = any(l and l in loc_l for l in locations_l)

                if loc_l == "not specified":
                    # Include "Not specified" jobs for country-level searches,
                    # but not for city-level searches
                    country_locs = {"usa", "united states", "uk", "canada", "germany"},
                    if any(l in country_locs for l in locations_l):
                        pass  # include
                    elif is_remote_match:
                        pass  # include remote match
                    else:
                        continue
                elif is_remote_match:
                    pass  # include remote match
                elif loc_match:
                    pass  # include location match
                else:
                    continue
            kept.append(idx)
        return kept

    @staticmethod
    def _exp_bucket_matches(job_exp_l: str, target_l: str) -> bool:
        bucket_map = {
            "intern": ["intern", "trainee", "new college graduate", "recent graduate", "entry-level"],
            "entry": ["entry", "junior", "0-2 years", "1 year", "no experience"],
            "mid": ["mid", "2-5 years", "3-5 years", "2+ years", "3+ years", "5+ years"],
            "senior": ["senior", "lead", "principal", "manager", "director", "10+ years"],
        }
        target_terms = bucket_map.get(target_l, [target_l])
        return any(term in job_exp_l for term in target_terms)

    @staticmethod
    def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        a_norm = a / (np.linalg.norm(a) + 1e-9)
        b_norm = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-9)
        return b_norm @ a_norm

    def search(
        self,
        query: str,
        profile: UserPreferenceProfile,
        top_k: int = 5,
    ) -> List[Tuple[JobPosting, float]]:
        if not self.jobs or self.embeddings is None or len(self.jobs) == 0:
            return []

        candidate_idxs = self._metadata_filter(
            locations=profile.preferred_locations or None,
            excluded_keywords=profile.excluded_keywords or None,
            experience_level=profile.experience_level,
            min_compensation=profile.min_compensation,
        )

        if not candidate_idxs:
            return []

        query_emb = self._embed_query(query)
        cand_embs = self.embeddings[candidate_idxs]
        sims = self._cosine_similarity(query_emb, cand_embs)

        # Apply similarity threshold
        valid = [(candidate_idxs[int(o)], float(sims[o])) for o in range(len(sims)) if sims[o] >= SIMILARITY_THRESHOLD]
        valid.sort(key=lambda x: -x[1])
        results: List[Tuple[JobPosting, float]] = []
        for idx, sim in valid[:top_k]:
            results.append((self.jobs[idx], sim))
        return results

    def get_job(self, job_id: str) -> Optional[JobPosting]:
        return self.job_index.get(job_id)
