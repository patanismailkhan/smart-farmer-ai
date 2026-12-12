"""Thread-safe multi-turn conversation memory and farmer context tracking."""

from __future__ import annotations

from dataclasses import dataclass, field
from threading import RLock
from typing import Any, Literal, Optional


@dataclass
class FarmerContext:
    farmer_location: str = "Guntur"
    last_crop: Optional[str] = None
    last_quantity_kg: float = 500.0
    preferred_language: Optional[Literal["te", "en"]] = None
    # Stored farmer eligibility profile collected conversationally (1-by-1 via chat/voice)
    eligibility_profile: dict[str, Any] = field(
        default_factory=lambda: {
            "is_tenant_farmer": None,
            "land_acres": None,
            "age": None,
            "has_irrigation_source": None,
            "income_tax_payer": None,
        }
    )
    interview_active: bool = False
    pending_slot: Optional[str] = None


@dataclass
class ConversationTurn:
    role: Literal["user", "assistant"]
    text: str
    language: str = "en"
    tools_used: list[str] = field(default_factory=list)


@dataclass
class SessionState:
    session_id: str
    context: FarmerContext = field(default_factory=FarmerContext)
    history: list[ConversationTurn] = field(default_factory=list)
    max_turns: int = 16


class ConversationMemory:
    """In-memory session store preserving farmer context & eligibility details across turns."""

    def __init__(self) -> None:
        self._sessions: dict[str, SessionState] = {}
        self._lock = RLock()

    def get_or_create(
        self,
        session_id: str,
        default_location: str = "Guntur",
    ) -> SessionState:
        with self._lock:
            if session_id not in self._sessions:
                self._sessions[session_id] = SessionState(
                    session_id=session_id,
                    context=FarmerContext(
                        farmer_location=default_location,
                    ),
                )
            return self._sessions[session_id]

    def update_context(
        self,
        session_id: str,
        farmer_location: Optional[str] = None,
        last_crop: Optional[str] = None,
        last_quantity_kg: Optional[float] = None,
        preferred_language: Optional[Literal["te", "en"]] = None,
    ) -> FarmerContext:
        with self._lock:
            state = self.get_or_create(session_id)
            if farmer_location:
                state.context.farmer_location = farmer_location.strip().title()
            if last_crop:
                state.context.last_crop = last_crop
            if last_quantity_kg and last_quantity_kg > 0:
                state.context.last_quantity_kg = float(last_quantity_kg)
            if preferred_language in ("te", "en"):
                state.context.preferred_language = preferred_language
            return state.context

    def update_eligibility_profile(
        self,
        session_id: str,
        updates: dict[str, Any],
        interview_active: Optional[bool] = None,
        pending_slot: Optional[str] = None,
    ) -> dict[str, Any]:
        with self._lock:
            state = self.get_or_create(session_id)
            for k, v in updates.items():
                if k in state.context.eligibility_profile and v is not None:
                    state.context.eligibility_profile[k] = v
            if interview_active is not None:
                state.context.interview_active = interview_active
            state.context.pending_slot = pending_slot
            return dict(state.context.eligibility_profile)

    def reset_eligibility_interview(self, session_id: str, keep_values: bool = False) -> None:
        with self._lock:
            state = self.get_or_create(session_id)
            if not keep_values:
                for k in state.context.eligibility_profile:
                    state.context.eligibility_profile[k] = None
            state.context.interview_active = False
            state.context.pending_slot = None

    def append_turn(
        self,
        session_id: str,
        role: Literal["user", "assistant"],
        text: str,
        language: str = "en",
        tools_used: Optional[list[str]] = None,
    ) -> None:
        with self._lock:
            state = self.get_or_create(session_id)
            state.history.append(
                ConversationTurn(
                    role=role,
                    text=text,
                    language=language,
                    tools_used=tools_used or [],
                )
            )
            if len(state.history) > state.max_turns * 2:
                state.history = state.history[-(state.max_turns * 2) :]

    def get_recent_history(self, session_id: str, limit: int = 8) -> list[dict[str, Any]]:
        with self._lock:
            state = self.get_or_create(session_id)
            return [
                {
                    "role": t.role,
                    "text": t.text,
                    "language": t.language,
                    "tools_used": t.tools_used,
                }
                for t in state.history[-limit:]
            ]

    def clear_session(self, session_id: str) -> None:
        with self._lock:
            self._sessions.pop(session_id, None)
