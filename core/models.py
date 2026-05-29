from typing import List, Literal, Optional
from pydantic import BaseModel, Field


class RawTurnRequest(BaseModel):
    raw_text: str
    user_id: str = "default"
    source: str = "reachy_conversation_app"
    interaction_mode: Literal["auto", "assistant", "tutor", "learning"] = "auto"
    requester_id: Optional[str] = None
    allow_interrupt: bool = True


class ShortTermTutorState(BaseModel):
    intent: str = "educator"
    interaction_mode: Literal["assistant", "tutor", "learning"] = "tutor"
    emotion: str = "neutral"
    subject: str = "general"
    subtopic: str = ""
    initial_attempt: str = ""
    current_attempt: str = ""
    problem_statement: str = ""
    current_step: str = ""
    missing_context: List[str] = Field(default_factory=list)
    teaching_method: str = "elicit_then_scaffold"
    teaching_state: str = "awaiting_problem"
    completion_state: str = "in_progress"
    likely_error_path: str = ""
    attempt_severity: str = "unknown"
    confidence: str = "low"


class AskResponse(BaseModel):
    response: str = ""
    mode: Literal["assistant", "educator"] = "educator"
    intent: str = "educator"
    gesture: str = "neutral"
    teaching_state: str = "awaiting_problem"
    route: Literal["llm", "deterministic_fallback", "deterministic_override"] = "llm"
    short_term_state: ShortTermTutorState
    profile_snapshot: dict
    session_summary: dict
    llm_error: Optional[str] = None