"""
Memory Agent - Decides SQL Updates

Has access to:
- Current query
- Message history in current chat session

Decides whether to update SQL database with:
- New patient profile info (age, sex, symptoms, etc.)
- New conversation turns
- New differential diagnoses

This agent ensures we don't forget context within the same chat.
"""

from __future__ import annotations

import logging
import re
from typing import Any

from ..inference.llm_engine import LLMEngine

logger = logging.getLogger(__name__)


class MemoryAgent:
    """Memory Agent that decides what clinical data to persist in SQL.

    Uses rule-based extraction to identify new patient demographics,
    symptoms, and differential diagnoses from conversation turns, then
    signals the session layer to update the patient profile.

    Attributes:
        engine: Shared LLMEngine instance (reserved for future LLM-based extraction).
    """

    def __init__(self, engine: LLMEngine) -> None:
        """Initialize the memory agent.

        Args:
            engine: Shared LLMEngine instance.
        """
        self.engine = engine

    def decide_updates(
        self,
        query: str,
        history: list[dict[str, Any]],
        current_profile: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Decide which SQL updates to perform based on the latest query.

        Extracts new medical information from the query and determines
        whether the patient profile, conversation history, or differential
        diagnoses should be updated.

        Args:
            query: The latest user message.
            history: Previous conversation turns.
            current_profile: Current patient profile dict (optional).

        Returns:
            Dict with keys: update_profile, extract_fields, store_turn,
            new_differential, and reason.
        """
        query_lower = query.lower()
        
        new_info = self._extract_new_medical_info(query)
        
        update_profile = len(new_info) > 0
        extract_fields = list(new_info.keys()) if update_profile else []
        
        store_turn = True
        
        new_differential = self._extract_differential(query, history)
        
        return {
            "update_profile": update_profile,
            "extract_fields": extract_fields,
            "store_turn": store_turn,
            "new_differential": new_differential,
            "reason": f"Detected new info: {new_info}" if new_info else "No new medical info",
        }
    
    def _extract_new_medical_info(self, query: str) -> dict[str, str]:
        # [MEMORY] Extract structured medical profile fields from free text query.
        # | AFFECTS: Session SQL storage, patient_context dict, episodic memory indexing.
        # | NOTE: Pattern matching is lightweight (no LLM). Age range 1-129, symptom list hardcoded.
        #   Duplicates not detected - caller must deduplicate against current_profile.
        info = {}
        query_lower = query.lower()

        age_match = None
        age_patterns = [
            r"\b(?:i am|i'm|im)\s+(\d{1,3})\b",
            r"\b(?:my\s+)?age\s+(?:is\s+)?(\d{1,3})\b",
            r"\b(\d{1,3})\s*[- ]?\s*(?:years?|yrs?|yr)\s*[- ]?\s*old\b",
            r"\b(\d{1,3})\s*(?:y/o|yo)\b",
            r"\[(\d{1,3})\s*[mf]\]",
            r"\b(\d{1,3})\s*[mf]\b",
        ]
        for pattern in age_patterns:
            match = re.search(pattern, query_lower)
            if match:
                raw = match.group(1)
                # Strict mode: no try/except. `match.group(1)` is always a
                # non-empty digit string because the regex uses `\d{1,3}`, so
                # `int()` is guaranteed to succeed — validate explicitly.
                if not raw.isdigit():
                    continue
                candidate = int(raw)
                if 0 < candidate < 130:
                    age_match = candidate
                    break
        if age_match is not None:
            info["age"] = str(age_match)

        sex = None
        if re.search(r"\b(female|woman|girl)\b", query_lower):
            sex = "female"
        elif re.search(r"\b(male|man|boy)\b", query_lower):
            sex = "male"
        else:
            mf_match = re.search(r"\b(\d{1,3})\s*([mf])\b", query_lower)
            if not mf_match:
                mf_match = re.search(r"\[(\d{1,3})\s*([mf])\]", query_lower)
            if mf_match:
                sex = "male" if mf_match.group(2) == "m" else "female"
        if sex:
            info["sex"] = sex
        
        symptom_words = [
            "headache", "fever", "cough", "pain", "nausea", "dizzy", 
            "tired", "fatigue", "stomach", "chest", "breath", "sleep",
            "appetite", "weight", "rash", "sore"
        ]
        symptoms = [s for s in symptom_words if s in query_lower]
        if symptoms:
            info["symptoms"] = ",".join(symptoms)
        
        return info
    
    def _extract_differential(
        self, 
        query: str, 
        history: list[dict[str, Any]]
    ) -> str | None:
        query_lower = query.lower()
        
        if any(p in query_lower for p in ["diagnosed with", "diagnosed as", "might be", "could be", "probably"]):
            words = query.split()
            for i, w in enumerate(words):
                if w.lower() in ["might", "could", "probably"]:
                    if i + 1 < len(words):
                        return words[i + 1]
        
        return None
    
    def should_update_profile(self, query: str, history: list[dict[str, Any]]) -> bool:
        """Determine whether the query contains new profile-worthy information.

        Args:
            query: The latest user message.
            history: Previous conversation turns.

        Returns:
            True if the query contains keywords suggesting new patient data.
        """
        query_lower = query.lower()
        
        profile_keywords = [
            "i am", "i'm", "my age", "i feel", "i have", "i experience",
            "symptom", "pain", "hurt", "feeling", "suffering"
        ]
        
        return any(kw in query_lower for kw in profile_keywords)
