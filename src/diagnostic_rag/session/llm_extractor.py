"""
LLM-based Structured Clinical Data Extraction.

Production-grade extraction using the local LLM engine to extract
structured clinical data from conversation turns.

Uses our LLMEngine (Mistral-7B with NF4 + TurboQuant) to extract:
age, sex, symptoms, medications, allergies, medical_history.
"""

from __future__ import annotations

from ..core.settings import settings
import json
import logging
from typing import Any

logger = logging.getLogger(__name__)

_EXTRACTION_SYSTEM = (
    "You are a clinical data extractor. Extract structured patient information "
    "from the conversation text. Respond ONLY with a valid JSON object, no other text.\n\n"
    "JSON schema:\n"
    "{\n"
    '  "age": <integer or null>,\n'
    '  "sex": <"male"|"female"|"other" or null>,\n'
    '  "symptoms": [<list of symptom strings>],\n'
    '  "medications": [<list of medication names>],\n'
    '  "allergies": [<list of allergy strings>],\n'
    '  "medical_history": <string summary or "">\n'
    "}\n\n"
    "Rules:\n"
    "- Extract ONLY what is explicitly stated\n"
    "- Use null for fields not mentioned\n"
    "- Use lowercase for all string values\n"
    "- Do NOT infer or guess"
)


def extract_clinical_data_with_llm(
    text: str,
    llm_engine: Any,
    max_tokens: int = settings.max_tokens,
) -> dict[str, Any]:
    """Extract structured clinical data from conversation text using the LLM.

    Prompts the LLM engine with a structured extraction schema and parses
    the JSON response into normalized clinical fields.

    Args:
        text: Raw conversation turn text to extract from.
        llm_engine: LLMEngine instance for generation.
        max_tokens: Maximum tokens for the extraction response.

    Returns:
        Dict with keys: age, sex, symptoms, medications, allergies,
        medical_history (only present when extracted from text).

    Raises:
        json.JSONDecodeError: If the LLM response cannot be parsed as JSON.
    """
    prompt = f"[INST] <<SYS>>\n{_EXTRACTION_SYSTEM}\n<</SYS>>\n\nExtract clinical data from:\n\n{text}[/INST]"

    result = llm_engine.generate(
        query=prompt,
        max_tokens=max_tokens,
        temperature=0.0,
    )

    raw = result["answer"].strip()
    
    json_str = _clean_json_response(raw)
    extracted = json.loads(json_str)
    
    return _normalize_extraction(extracted)


def _clean_json_response(raw: str) -> str:
    """Clean LLM response to extract pure JSON."""
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        first_newline = cleaned.find("\n")
        if first_newline != -1:
            cleaned = cleaned[first_newline + 1:]
        if cleaned.endswith("```"):
            cleaned = cleaned[:-3]
        cleaned = cleaned.strip()

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start >= 0 and end > start:
        return cleaned[start:end + 1]

    return cleaned


def _normalize_extraction(data: dict[str, Any]) -> dict[str, Any]:
    """Normalize and validate extracted clinical data."""
    result: dict[str, Any] = {}

    age = data.get("age")
    if isinstance(age, (int, float)) and 0 < age < 130:
        result["age"] = int(age)

    sex = data.get("sex")
    if isinstance(sex, str) and sex.lower() in {"male", "female", "other"}:
        result["sex"] = sex.lower()

    symptoms = data.get("symptoms", [])
    if isinstance(symptoms, list):
        result["symptoms"] = [
            s.lower().strip() for s in symptoms
            if isinstance(s, str) and len(s.strip()) > 1
        ]

    medications = data.get("medications", [])
    if isinstance(medications, list):
        result["medications"] = [
            m.lower().strip() for m in medications
            if isinstance(m, str) and len(m.strip()) > 1
        ]

    allergies = data.get("allergies", [])
    if isinstance(allergies, list):
        result["allergies"] = [
            a.lower().strip() for a in allergies
            if isinstance(a, str) and len(a.strip()) > 1
        ]

    history = data.get("medical_history", "")
    if isinstance(history, str):
        result["medical_history"] = history.strip()

    return result