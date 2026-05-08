"""SessionService — ``/session/*`` use cases.

Implements the Service Layer pattern for the six session-management
endpoints: create, add_turn, resolve, get_profile, get_history, and
list_recent. Each method converts ``ValueError`` from the underlying
``PatientSessionManager`` into the appropriate ``HTTPException`` at
this single service-layer boundary.
"""

from __future__ import annotations

from dataclasses import asdict

from fastapi import HTTPException

from ...core.container import Container
from ..schemas.session import (
    ChatHistoryResponse,
    PatientProfileResponse,
    SessionCreateRequest,
    SessionCreateResponse,
    SessionListResponse,
    SessionResolveRequest,
    SessionResolveResponse,
    SessionTurnRequest,
    SessionTurnResponse,
)


class SessionService:
    """Service Layer: patient session lifecycle.

    Implements the Service Layer pattern. Wraps the
    ``PatientSessionManager`` and ``EpisodicRetriever`` behind six
    typed methods so the FastAPI adapters stay thin and the
    ``ValueError`` → ``HTTPException`` translation lives in one place.

    Thread-safety:
        Not thread-safe. Backed by a SQLite database in WAL mode; the
        manager itself serializes writes per-connection but concurrent
        invocations of the same ``SessionService`` instance are not
        guaranteed safe.

    Attributes:
        _c: The composition-root ``Container`` instance used to access
            the shared session manager and episodic retriever.
    """

    def __init__(self, container: Container) -> None:
        """Initialize the service with the composition-root container.

        Args:
            container: The shared ``Container`` instance.
        """
        self._c = container

    def create(self, request: SessionCreateRequest) -> SessionCreateResponse:
        """Create a new patient session.

        Args:
            request: The validated ``SessionCreateRequest`` with
                optional demographics (``age``, ``sex``) and
                ``chief_complaint``.

        Returns:
            A ``SessionCreateResponse`` carrying the newly-minted
            ``session_id`` and the serialized initial profile.
        """
        sessions = self._c.session_manager
        session_id = sessions.create_session(
            age=request.age,
            sex=request.sex,
            chief_complaint=request.chief_complaint,
        )
        profile = sessions.get_profile(session_id)
        return SessionCreateResponse(
            session_id=session_id, profile=asdict(profile)
        )

    def add_turn(self, request: SessionTurnRequest) -> SessionTurnResponse:
        """Append a conversation turn and auto-update the profile.

        Args:
            request: The validated ``SessionTurnRequest`` with the
                target ``session_id``, ``role``, and ``content``.

        Returns:
            A ``SessionTurnResponse`` carrying the same ``session_id``
            and the serialized updated profile.

        Raises:
            HTTPException: 404 when the ``session_id`` is unknown.
        """
        try:
            profile = self._c.session_manager.update_from_turn(
                request.session_id, request.role, request.content
            )
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return SessionTurnResponse(
            session_id=request.session_id, profile=asdict(profile)
        )

    def resolve(
        self, request: SessionResolveRequest
    ) -> SessionResolveResponse:
        """Resolve a case and embed it into episodic memory.

        Args:
            request: The validated ``SessionResolveRequest`` with the
                ``session_id``, ``final_diagnosis``, and
                ``evidence_trail``.

        Returns:
            A ``SessionResolveResponse`` carrying the new case's
            ``case_id``, the originating ``session_id``, the
            ``final_diagnosis``, and an
            ``episodic_memory_updated`` flag indicating whether the
            episodic retriever ingested the case.

        Raises:
            HTTPException: 400 when the session is already resolved
                (the underlying ``ValueError`` from
                ``resolve_case``).
        """
        sessions = self._c.session_manager
        episodic = self._c.episodic_retriever
        try:
            resolved = sessions.resolve_case(
                request.session_id,
                request.final_diagnosis,
                request.evidence_trail,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        added = episodic.add_cases([resolved])
        return SessionResolveResponse(
            case_id=resolved.case_id,
            session_id=resolved.session_id,
            final_diagnosis=resolved.final_diagnosis,
            episodic_memory_updated=added > 0,
        )

    def get_profile(self, session_id: str) -> PatientProfileResponse:
        """Return the full patient profile.

        Args:
            session_id: The patient session identifier.

        Returns:
            A ``PatientProfileResponse`` populated from the
            serialized ``PatientProfile`` dataclass.

        Raises:
            HTTPException: 404 when the ``session_id`` is unknown.
        """
        try:
            profile = self._c.session_manager.get_profile(session_id)
        except ValueError as exc:
            raise HTTPException(
                status_code=404, detail="Session not found"
            ) from exc
        return PatientProfileResponse(**asdict(profile))

    def get_history(self, session_id: str) -> ChatHistoryResponse:
        """Return the session's conversation history.

        Args:
            session_id: The patient session identifier.

        Returns:
            A ``ChatHistoryResponse`` carrying the ``session_id`` and
            the ordered list of ``{"role", "content"}`` turns.

        Raises:
            HTTPException: 404 when the ``session_id`` is unknown.
        """
        try:
            self._c.session_manager.get_profile(session_id)
        except ValueError as exc:
            raise HTTPException(
                status_code=404, detail="Session not found"
            ) from exc
        turns = self._c.session_manager.get_conversation_history(session_id)
        return ChatHistoryResponse(session_id=session_id, turns=turns)

    def list_recent(self, limit: int) -> SessionListResponse:
        """Return recently updated sessions with titles.

        Args:
            limit: Maximum number of sessions to return, in descending
                ``updated_at`` order.

        Returns:
            A ``SessionListResponse`` carrying the list of session
            summary dicts. Each dict is enriched with a ``title`` field
            derived from the first user message or chief complaint.
        """
        sessions = self._c.session_manager
        rows = sessions.list_sessions(limit=limit)
        enriched = []
        for row in rows:
            sid = row["session_id"]
            row["title"] = sessions.session_title(sid)
            enriched.append(row)
        return SessionListResponse(sessions=enriched)

    def delete(self, session_id: str) -> dict[str, str]:
        """Permanently delete a session and all its data.

        Args:
            session_id: The session to delete.

        Returns:
            A dict with the deleted ``session_id`` and a status message.

        Raises:
            HTTPException: 400 when ``session_id`` is empty.
        """
        try:
            self._c.session_manager.delete_session(session_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"session_id": session_id, "status": "deleted"}
