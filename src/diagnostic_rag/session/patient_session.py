"""
Patient Session Manager — SQLite-backed structured patient profiles.

Every patient gets a session ID with a structured SQLite profile containing:
    - age, sex, allergies, medications, symptoms, medical history
    - Auto-updates every turn from conversation context
    - Completed cases embed into episodic memory as training signals

Schema Design:
    sessions       — One row per patient session (demographics + metadata)
    session_turns  — Conversation history with extracted clinical data per turn
    session_symptoms — Normalized symptom list per session
    session_medications — Current medication list per session
    session_allergies   — Known allergies per session
    resolved_cases — Completed diagnostic journeys for episodic memory

Thread safety: All operations use connection-per-call pattern with WAL mode
for concurrent read/write access from the API server.
"""

from __future__ import annotations

import json
import logging
import sqlite3
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Generator

from ..core.settings import settings
from ..core.text_ops import unique_normalized
from .llm_extractor import extract_clinical_data_with_llm

logger = logging.getLogger(__name__)


# ─── Data Models ──────────────────────────────────────────────────────────────


@dataclass
class PatientProfile:
    """Structured patient profile that auto-updates each turn.

    Attributes:
        session_id: Unique identifier for this patient session.
        age: Patient age (None if not yet extracted).
        sex: Patient sex (None if not yet extracted).
        chief_complaint: Primary presenting complaint.
        symptoms: List of reported symptoms.
        medications: List of current medications.
        allergies: List of known allergies.
        medical_history: Free-text medical history.
        turn_count: Number of conversation turns.
        created_at: Session creation timestamp.
        updated_at: Last update timestamp.
        resolved: Whether this case has been resolved with a final diagnosis.
        final_diagnosis: The concluded diagnosis (set on resolution).
        differential: List of differential diagnoses considered.
    """
    session_id: str
    age: int | None = None
    sex: str | None = None
    chief_complaint: str = ""
    symptoms: list[str] = field(default_factory=list)
    medications: list[str] = field(default_factory=list)
    allergies: list[str] = field(default_factory=list)
    medical_history: str = ""
    turn_count: int = 0
    created_at: str = ""
    updated_at: str = ""
    resolved: bool = False
    final_diagnosis: str | None = None
    differential: list[str] = field(default_factory=list)


@dataclass
class ResolvedCase:
    """A completed patient journey for episodic memory embedding.

    These become self-supervised training signals: each resolved case
    captures the full path from presentation to final diagnosis.

    Attributes:
        case_id: Unique case identifier.
        session_id: Originating session.
        presentation: Initial patient presentation text.
        symptoms: All symptoms identified during the case.
        differential: Differential diagnoses considered.
        final_diagnosis: Concluded diagnosis.
        evidence_trail: Key evidence documents that led to the diagnosis.
        resolved_at: When the case was resolved.
    """
    case_id: str
    session_id: str
    presentation: str
    symptoms: list[str]
    differential: list[str]
    final_diagnosis: str
    evidence_trail: list[str]
    resolved_at: str


# ─── SQLite Schema ────────────────────────────────────────────────────────────

_SCHEMA_SQL = """
-- Patient sessions with structured demographics
CREATE TABLE IF NOT EXISTS sessions (
    session_id    TEXT PRIMARY KEY,
    age           INTEGER,
    sex           TEXT,
    chief_complaint TEXT DEFAULT '',
    medical_history TEXT DEFAULT '',
    turn_count    INTEGER DEFAULT 0,
    resolved      INTEGER DEFAULT 0,
    final_diagnosis TEXT,
    created_at    TEXT NOT NULL,
    updated_at    TEXT NOT NULL
);

-- Symptoms extracted per session (normalized, deduplicated)
CREATE TABLE IF NOT EXISTS session_symptoms (
    session_id TEXT NOT NULL,
    symptom    TEXT NOT NULL,
    reported_turn INTEGER DEFAULT 0,
    PRIMARY KEY (session_id, symptom),
    FOREIGN KEY (session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
);

-- Current medications per session
CREATE TABLE IF NOT EXISTS session_medications (
    session_id TEXT NOT NULL,
    medication TEXT NOT NULL,
    PRIMARY KEY (session_id, medication),
    FOREIGN KEY (session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
);

-- Known allergies per session
CREATE TABLE IF NOT EXISTS session_allergies (
    session_id TEXT NOT NULL,
    allergy    TEXT NOT NULL,
    PRIMARY KEY (session_id, allergy),
    FOREIGN KEY (session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
);

-- Conversation turns with raw text and extracted data
CREATE TABLE IF NOT EXISTS session_turns (
    turn_id    INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    role       TEXT NOT NULL CHECK(role IN ('user', 'assistant')),
    content    TEXT NOT NULL,
    extracted_data TEXT DEFAULT '{}',  -- JSON blob of extracted clinical data
    created_at TEXT NOT NULL,
    FOREIGN KEY (session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
);

-- Differential diagnoses considered during the session
CREATE TABLE IF NOT EXISTS session_differential (
    session_id TEXT NOT NULL,
    diagnosis  TEXT NOT NULL,
    confidence REAL DEFAULT 0.0,
    turn_added INTEGER DEFAULT 0,
    PRIMARY KEY (session_id, diagnosis),
    FOREIGN KEY (session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
);

-- Per-turn hypothesis snapshots (H1 suspected + H2 dangerous mimic).
-- Persisted so follow-up turns can reason contrastively against the
-- prior working theory without re-running the hypothesis engine.
CREATE TABLE IF NOT EXISTS session_hypotheses (
    turn_id      INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id   TEXT NOT NULL,
    h1_diagnosis TEXT NOT NULL,
    h1_confidence REAL DEFAULT 0.0,
    h1_rationale TEXT DEFAULT '',
    h2_diagnosis TEXT NOT NULL,
    h2_confidence REAL DEFAULT 0.0,
    h2_rationale TEXT DEFAULT '',
    created_at   TEXT NOT NULL,
    FOREIGN KEY (session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_hypotheses_session ON session_hypotheses(session_id, turn_id DESC);

-- Resolved cases for episodic memory
CREATE TABLE IF NOT EXISTS resolved_cases (
    case_id        TEXT PRIMARY KEY,
    session_id     TEXT NOT NULL UNIQUE,
    presentation   TEXT NOT NULL,
    symptoms       TEXT NOT NULL,       -- JSON array
    differential   TEXT NOT NULL,       -- JSON array
    final_diagnosis TEXT NOT NULL,
    evidence_trail TEXT NOT NULL,       -- JSON array of source doc IDs
    resolved_at    TEXT NOT NULL,
    FOREIGN KEY (session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
);

-- Indexes for efficient querying
CREATE INDEX IF NOT EXISTS idx_turns_session ON session_turns(session_id);
CREATE INDEX IF NOT EXISTS idx_cases_resolved ON resolved_cases(resolved_at);
"""


# ─── Session Manager ─────────────────────────────────────────────────────────


class PatientSessionManager:
    """
    Manages patient sessions with auto-updating SQLite profiles.

    Thread-safe via WAL mode and connection-per-operation pattern.
    Each patient gets a unique session_id, and their profile auto-updates
    every conversation turn as new clinical information is extracted.

    Completed cases are stored as resolved_cases for embedding into
    the episodic memory retrieval layer.

    Usage:
        manager = PatientSessionManager()
        session_id = manager.create_session()
        manager.update_from_turn(session_id, "user", "I have chest pain...")
        profile = manager.get_profile(session_id)
    """

    def __init__(self, db_path: Path | None = None) -> None:
        """
        Initialize the session manager and create schema if needed.

        Args:
            db_path: Path to SQLite database. Defaults to settings.sessions_db_path.
        """
        self.db_path = db_path or settings.sessions_db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize_schema()

    @contextmanager
    def _connect(self) -> Generator[sqlite3.Connection, None, None]:
        # [SESSION] Create connection with WAL mode for concurrent read/write access.
        # | AFFECTS: All CRUD operations, concurrent API requests, episodic memory queries.
        # | NOTE: WAL (Write-Ahead Logging) allows readers and writers simultaneously.
        #   Connection-per-operation pattern prevents stale connection issues. Foreign keys enforced.
        conn = sqlite3.connect(str(self.db_path), timeout=30)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA foreign_keys=ON")
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _initialize_schema(self) -> None:
        """Create all tables if they don't exist."""
        with self._connect() as conn:
            conn.executescript(_SCHEMA_SQL)
        logger.info("Patient session database initialized: %s", self.db_path)

    def create_session(
        self,
        age: int | None = None,
        sex: str | None = None,
        chief_complaint: str = "",
    ) -> str:
        """Create a new patient session with optional demographics.

        Args:
            age: Patient age (optional, can be populated later).
            sex: Patient sex (optional, can be populated later).
            chief_complaint: Primary presenting complaint text.

        Returns:
            Newly generated UUID session identifier.
        """
        # [SESSION] Create new patient session with demographics and initial timestamp.
        # | AFFECTS: All downstream queries, episode memory tracking, resolved case storage.
        # | NOTE: Session IDs are UUIDs (guaranteed unique). Timestamps in UTC ISO format.
        #   Demographics can be populated later (optional at creation time).
        session_id = str(uuid.uuid4())
        now = datetime.now(timezone.utc).isoformat()

        with self._connect() as conn:
            conn.execute(
                """INSERT INTO sessions
                   (session_id, age, sex, chief_complaint, created_at, updated_at)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (session_id, age, sex, chief_complaint, now, now),
            )

        logger.info("Created session: %s", session_id)
        return session_id

    def get_or_create_profile(
        self, session_id: str | None
    ) -> tuple[str, PatientProfile]:
        """Return a profile for ``session_id``, provisioning one if needed.

        This is the no-fallback replacement for the
        ``try: sessions.get_profile(id) except ValueError: ...`` pattern
        that previously appeared at every /diagnose branch. The method
        checks for row existence via SQL and only provisions a new
        session when either (a) ``session_id`` is ``None`` or
        (b) no row matches the supplied id.

        Args:
            session_id: The caller-supplied session id, or ``None`` for
                a fresh session.

        Returns:
            A tuple of ``(effective_session_id, profile)`` where
            ``effective_session_id`` equals the input when a profile
            already exists and is a newly-minted UUID otherwise.
        """
        effective_id = session_id
        if effective_id is not None:
            with self._connect() as conn:
                exists = conn.execute(
                    "SELECT 1 FROM sessions WHERE session_id = ?",
                    (effective_id,),
                ).fetchone()
            if exists is None:
                effective_id = None

        if effective_id is None:
            effective_id = self.create_session()

        return effective_id, self.get_profile(effective_id)

    def get_profile(self, session_id: str) -> PatientProfile:
        """
        Load a complete patient profile from SQLite.

        Args:
            session_id: The session to load.

        Returns:
            PatientProfile with all current data.

        Raises:
            ValueError: If session_id does not exist.
        """
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()

            if row is None:
                raise ValueError(f"Session not found: {session_id}")

            symptoms = [
                r["symptom"]
                for r in conn.execute(
                    "SELECT symptom FROM session_symptoms WHERE session_id = ?",
                    (session_id,),
                ).fetchall()
            ]
            medications = [
                r["medication"]
                for r in conn.execute(
                    "SELECT medication FROM session_medications WHERE session_id = ?",
                    (session_id,),
                ).fetchall()
            ]
            allergies = [
                r["allergy"]
                for r in conn.execute(
                    "SELECT allergy FROM session_allergies WHERE session_id = ?",
                    (session_id,),
                ).fetchall()
            ]
            differential = [
                r["diagnosis"]
                for r in conn.execute(
                    "SELECT diagnosis FROM session_differential WHERE session_id = ? ORDER BY confidence DESC",
                    (session_id,),
                ).fetchall()
            ]

        return PatientProfile(
            session_id=row["session_id"],
            age=row["age"],
            sex=row["sex"],
            chief_complaint=row["chief_complaint"],
            symptoms=symptoms,
            medications=medications,
            allergies=allergies,
            medical_history=row["medical_history"],
            turn_count=row["turn_count"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            resolved=bool(row["resolved"]),
            final_diagnosis=row["final_diagnosis"],
            differential=differential,
        )

    def update_from_turn(
        self,
        session_id: str,
        role: str,
        content: str,
        extracted: dict[str, Any] | None = None,
        llm_model: Any = None,
    ) -> PatientProfile:
        """
        Update the patient profile from a new conversation turn.

        Uses the loaded LLM for production-grade structured extraction of
        clinical data (age, sex, symptoms, medications, allergies) from
        conversation text.

        Args:
            session_id: The session to update.
            role: 'user' or 'assistant'.
            content: The conversation turn text.
            extracted: Pre-extracted clinical data dict (optional). If None,
                      extraction is performed via LLM.
            llm_model: Loaded llama-cpp-python Llama instance for structured
                      extraction. Required if extracted is None.

        Returns:
            Updated PatientProfile.
        """
        now = datetime.now(timezone.utc).isoformat()

        # Extract clinical data if not provided
        if extracted is None:
            if llm_model is None:
                raise ValueError(
                    "LLM model is required for structured clinical extraction."
                )
            extracted = extract_clinical_data_with_llm(content, llm_model)
        extracted = self._normalize_extracted_payload(extracted)

        with self._connect() as conn:
            # Record the turn
            conn.execute(
                """INSERT INTO session_turns (session_id, role, content, extracted_data, created_at)
                   VALUES (?, ?, ?, ?, ?)""",
                (session_id, role, content, json.dumps(extracted), now),
            )

            # Update turn count and timestamp
            conn.execute(
                "UPDATE sessions SET turn_count = turn_count + 1, updated_at = ? WHERE session_id = ?",
                (now, session_id),
            )

            # Update demographics if extracted
            if extracted.get("age"):
                conn.execute(
                    "UPDATE sessions SET age = ? WHERE session_id = ? AND age IS NULL",
                    (extracted["age"], session_id),
                )
            if extracted.get("sex"):
                conn.execute(
                    "UPDATE sessions SET sex = ? WHERE session_id = ? AND sex IS NULL",
                    (extracted["sex"], session_id),
                )

            # Add new symptoms
            for symptom in extracted.get("symptoms", []):
                conn.execute(
                    """INSERT OR IGNORE INTO session_symptoms (session_id, symptom, reported_turn)
                       VALUES (?, ?, (SELECT turn_count FROM sessions WHERE session_id = ?))""",
                    (session_id, symptom, session_id),
                )

            # Add new medications
            for med in extracted.get("medications", []):
                conn.execute(
                    "INSERT OR IGNORE INTO session_medications (session_id, medication) VALUES (?, ?)",
                    (session_id, med),
                )

            # Add new allergies
            for allergy in extracted.get("allergies", []):
                conn.execute(
                    "INSERT OR IGNORE INTO session_allergies (session_id, allergy) VALUES (?, ?)",
                    (session_id, allergy),
                )

        return self.get_profile(session_id)

    def apply_extracted_fields(
        self,
        session_id: str,
        extracted: dict[str, Any],
    ) -> PatientProfile:
        """
        Merge extracted clinical fields onto the existing profile without
        appending a conversation turn.

        This is used by the memory agent to update demographics, symptoms,
        medications, and allergies discovered from the conversation without
        duplicating the conversation entry that was already recorded by
        update_from_turn earlier in the request.

        Args:
            session_id: The session to update.
            extracted: Dict of extracted clinical data (symptoms, medications,
                      allergies, age, sex, medical_history).

        Returns:
            Updated PatientProfile.
        """
        now = datetime.now(timezone.utc).isoformat()
        extracted = self._normalize_extracted_payload(extracted)

        with self._connect() as conn:
            # Update timestamp
            conn.execute(
                "UPDATE sessions SET updated_at = ? WHERE session_id = ?",
                (now, session_id),
            )

            # Update demographics if extracted
            if extracted.get("age"):
                conn.execute(
                    "UPDATE sessions SET age = ? WHERE session_id = ? AND age IS NULL",
                    (extracted["age"], session_id),
                )
            if extracted.get("sex"):
                conn.execute(
                    "UPDATE sessions SET sex = ? WHERE session_id = ? AND sex IS NULL",
                    (extracted["sex"], session_id),
                )

            # Add new symptoms
            for symptom in extracted.get("symptoms", []):
                conn.execute(
                    """INSERT OR IGNORE INTO session_symptoms (session_id, symptom, reported_turn)
                       VALUES (?, ?, (SELECT turn_count FROM sessions WHERE session_id = ?))""",
                    (session_id, symptom, session_id),
                )

            # Add new medications
            for med in extracted.get("medications", []):
                conn.execute(
                    "INSERT OR IGNORE INTO session_medications (session_id, medication) VALUES (?, ?)",
                    (session_id, med),
                )

            # Add new allergies
            for allergy in extracted.get("allergies", []):
                conn.execute(
                    "INSERT OR IGNORE INTO session_allergies (session_id, allergy) VALUES (?, ?)",
                    (session_id, allergy),
                )

        return self.get_profile(session_id)

    def resolve_case(
        self,
        session_id: str,
        final_diagnosis: str,
        evidence_trail: list[str],
    ) -> ResolvedCase:
        """
        Mark a session as resolved and create an episodic memory entry.

        This is the self-supervised learning signal: completed cases
        (presentation → differential → final diagnosis) are stored for
        embedding into the episodic retrieval layer.

        Args:
            session_id: The session to resolve.
            final_diagnosis: The concluded diagnosis.
            evidence_trail: List of source document IDs that supported the diagnosis.

        Returns:
            ResolvedCase ready for episodic memory embedding.

        Raises:
            ValueError: If session is already resolved or doesn't exist.
        """
        profile = self.get_profile(session_id)

        if profile.resolved:
            raise ValueError(f"Session {session_id} is already resolved")

        case_id = str(uuid.uuid4())
        now = datetime.now(timezone.utc).isoformat()

        # Build presentation text from first turn
        with self._connect() as conn:
            first_turn = conn.execute(
                "SELECT content FROM session_turns WHERE session_id = ? AND role = 'user' ORDER BY turn_id LIMIT 1",
                (session_id,),
            ).fetchone()
            presentation = first_turn["content"] if first_turn else profile.chief_complaint

            # Mark session as resolved
            conn.execute(
                "UPDATE sessions SET resolved = 1, final_diagnosis = ?, updated_at = ? WHERE session_id = ?",
                (final_diagnosis, now, session_id),
            )

            # Create resolved case record
            conn.execute(
                """INSERT INTO resolved_cases
                   (case_id, session_id, presentation, symptoms, differential,
                    final_diagnosis, evidence_trail, resolved_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    case_id,
                    session_id,
                    presentation,
                    json.dumps(profile.symptoms),
                    json.dumps(profile.differential),
                    final_diagnosis,
                    json.dumps(evidence_trail),
                    now,
                ),
            )

        logger.info("Case resolved: %s → %s", session_id, final_diagnosis)

        return ResolvedCase(
            case_id=case_id,
            session_id=session_id,
            presentation=presentation,
            symptoms=profile.symptoms,
            differential=profile.differential,
            final_diagnosis=final_diagnosis,
            evidence_trail=evidence_trail,
            resolved_at=now,
        )

    def get_unembedded_cases(self) -> list[ResolvedCase]:
        """
        Retrieve all resolved cases that haven't been embedded into episodic memory yet.

        Returns:
            List of ResolvedCase objects.
        """
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM resolved_cases ORDER BY resolved_at"
            ).fetchall()

        return [
            ResolvedCase(
                case_id=r["case_id"],
                session_id=r["session_id"],
                presentation=r["presentation"],
                symptoms=json.loads(r["symptoms"]),
                differential=json.loads(r["differential"]),
                final_diagnosis=r["final_diagnosis"],
                evidence_trail=json.loads(r["evidence_trail"]),
                resolved_at=r["resolved_at"],
            )
            for r in rows
        ]

    def list_sessions(self, limit: int = 50) -> list[dict[str, Any]]:
        """List recent sessions with summary information.

        Args:
            limit: Maximum number of sessions to return.

        Returns:
            List of dicts with session_id, age, sex, chief_complaint,
            turn_count, resolved, and created_at fields.
        """
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT session_id, age, sex, chief_complaint, turn_count, resolved, created_at "
                "FROM sessions ORDER BY updated_at DESC LIMIT ?",
                (limit,),
            ).fetchall()

        return [dict(r) for r in rows]

    def get_conversation_history(self, session_id: str) -> list[dict[str, str]]:
        """
        Get full conversation history for a session.

        Args:
            session_id: The session to retrieve.

        Returns:
            List of {"role": str, "content": str} dicts.
        """
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT role, content FROM session_turns WHERE session_id = ? ORDER BY turn_id",
                (session_id,),
            ).fetchall()

        return [{"role": r["role"], "content": r["content"]} for r in rows]

    def add_differential(
        self,
        session_id: str,
        diagnosis: str,
        confidence: float = 0.0,
    ) -> None:
        """
        Add or update a differential diagnosis for the session.

        Args:
            session_id: The session.
            diagnosis: The differential diagnosis to add.
            confidence: Confidence score (0.0 to 1.0).
        """
        with self._connect() as conn:
            conn.execute(
                """INSERT INTO session_differential (session_id, diagnosis, confidence, turn_added)
                   VALUES (?, ?, ?, (SELECT turn_count FROM sessions WHERE session_id = ?))
                   ON CONFLICT(session_id, diagnosis) DO UPDATE SET confidence = ?""",
                (session_id, diagnosis, confidence, session_id, confidence),
            )

    def delete_session(self, session_id: str) -> None:
        """Permanently delete a session and all its associated data.

        Removes the session row plus all child turns, differentials, and
        extracted-field records via ON DELETE CASCADE. Idempotent: calling
        delete on a non-existent session_id is a no-op.

        Args:
            session_id: The session to delete.

        Raises:
            ValueError: If ``session_id`` is empty.
        """
        if not session_id:
            raise ValueError("session_id is required for deletion")
        with self._connect() as conn:
            conn.execute("DELETE FROM sessions WHERE session_id = ?", (session_id,))

    def append_hypothesis(
        self,
        session_id: str,
        h1_diagnosis: str,
        h1_confidence: float,
        h1_rationale: str,
        h2_diagnosis: str,
        h2_confidence: float,
        h2_rationale: str,
    ) -> None:
        """Persist a hypothesis snapshot so follow-up turns can reason against it.

        Args:
            session_id: The owning session.
            h1_diagnosis: Suspected primary diagnosis.
            h1_confidence: Suspected diagnosis confidence (0.0-1.0).
            h1_rationale: Short reasoning string for H1.
            h2_diagnosis: Dangerous-mimic diagnosis.
            h2_confidence: Dangerous-mimic confidence (0.0-1.0).
            h2_rationale: Short reasoning string for H2.

        Raises:
            ValueError: If ``session_id`` is empty.
        """
        if not session_id:
            raise ValueError("session_id is required")
        from datetime import datetime, timezone
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """INSERT INTO session_hypotheses (
                    session_id, h1_diagnosis, h1_confidence, h1_rationale,
                    h2_diagnosis, h2_confidence, h2_rationale, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    session_id,
                    h1_diagnosis, float(h1_confidence), h1_rationale,
                    h2_diagnosis, float(h2_confidence), h2_rationale,
                    now,
                ),
            )

    def recent_hypotheses(
        self, session_id: str, limit: int = 10
    ) -> list[dict[str, Any]]:
        """Return the most recent hypothesis snapshots for a session.

        Args:
            session_id: The session to query.
            limit: Maximum number of snapshots to return, ordered by
                most-recent first.

        Returns:
            A list of dicts with keys ``h1_diagnosis``, ``h1_confidence``,
            ``h1_rationale``, ``h2_diagnosis``, ``h2_confidence``,
            ``h2_rationale``, and ``created_at``. Empty list when no
            hypotheses have been stored yet.
        """
        with self._connect() as conn:
            rows = conn.execute(
                """SELECT h1_diagnosis, h1_confidence, h1_rationale,
                          h2_diagnosis, h2_confidence, h2_rationale, created_at
                   FROM session_hypotheses
                   WHERE session_id = ?
                   ORDER BY turn_id DESC
                   LIMIT ?""",
                (session_id, limit),
            ).fetchall()
        return [dict(r) for r in rows]

    def session_title(self, session_id: str) -> str:
        """Return a short, human-readable title for a session.

        Uses the first user message (trimmed to 60 chars) as the title.
        Falls back to the chief complaint if no turns exist yet.

        Args:
            session_id: The session to fetch a title for.

        Returns:
            A short title string, or "New chat" if neither exists.
        """
        with self._connect() as conn:
            row = conn.execute(
                "SELECT content FROM session_turns WHERE session_id = ? AND role = 'user' "
                "ORDER BY turn_id LIMIT 1",
                (session_id,),
            ).fetchone()
            if row and row["content"]:
                content = row["content"].strip()
                return (content[:60] + "…") if len(content) > 60 else content
            row2 = conn.execute(
                "SELECT chief_complaint FROM sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            if row2 and row2["chief_complaint"]:
                return row2["chief_complaint"][:60]
        return "New chat"

    @staticmethod
    def _normalize_extracted_payload(extracted: dict[str, Any]) -> dict[str, Any]:
        """Normalize extracted payload and guarantee expected keys."""
        normalized: dict[str, Any] = {
            "symptoms": unique_normalized(extracted.get("symptoms", [])),
            "medications": unique_normalized(extracted.get("medications", [])),
            "allergies": unique_normalized(extracted.get("allergies", [])),
        }
        age = extracted.get("age")
        if isinstance(age, int) and 0 < age < 130:
            normalized["age"] = age
        sex = extracted.get("sex")
        if isinstance(sex, str) and sex in {"male", "female", "other"}:
            normalized["sex"] = sex
        history = extracted.get("medical_history")
        if isinstance(history, str) and history.strip():
            normalized["medical_history"] = history.strip()
        return normalized

    def stats(self) -> dict[str, Any]:
        """Return database statistics.

        Returns:
            Dict with total_sessions, active_sessions, resolved_cases,
            total_turns, and db_path.
        """
        with self._connect() as conn:
            total_sessions = conn.execute("SELECT COUNT(*) FROM sessions").fetchone()[0]
            active_sessions = conn.execute(
                "SELECT COUNT(*) FROM sessions WHERE resolved = 0"
            ).fetchone()[0]
            resolved_cases = conn.execute(
                "SELECT COUNT(*) FROM resolved_cases"
            ).fetchone()[0]
            total_turns = conn.execute(
                "SELECT COUNT(*) FROM session_turns"
            ).fetchone()[0]

        return {
            "total_sessions": total_sessions,
            "active_sessions": active_sessions,
            "resolved_cases": resolved_cases,
            "total_turns": total_turns,
            "db_path": str(self.db_path),
        }
