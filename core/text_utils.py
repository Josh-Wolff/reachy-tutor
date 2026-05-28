# core/text_utils.py

from typing import List
from core.models import ShortTermTutorState


def clean_llm_text(value: str) -> str:
    cleaned = str(value or "").strip()
    if cleaned.lower() in {"unknown", "none", "null", "n/a"}:
        return ""
    return cleaned


def sanitize_missing_context(values: List[str]) -> List[str]:
    cleaned = []
    seen = set()

    for value in values:
        item = clean_llm_text(value)
        if item and item not in seen:
            cleaned.append(item)
            seen.add(item)

    return cleaned


def sanitize_state(state: ShortTermTutorState) -> ShortTermTutorState:
    state.intent = clean_llm_text(state.intent) or "educator"
    state.emotion = clean_llm_text(state.emotion) or "neutral"
    state.subject = clean_llm_text(state.subject) or "general"
    state.subtopic = clean_llm_text(state.subtopic)
    state.initial_attempt = clean_llm_text(state.initial_attempt)
    state.current_attempt = clean_llm_text(state.current_attempt)
    state.problem_statement = clean_llm_text(state.problem_statement)
    state.current_step = clean_llm_text(state.current_step)
    state.missing_context = sanitize_missing_context(state.missing_context)
    state.teaching_method = clean_llm_text(state.teaching_method) or "empathetic_elicit_then_scaffold"
    state.teaching_state = clean_llm_text(state.teaching_state) or "awaiting_problem"
    state.completion_state = clean_llm_text(state.completion_state) or "in_progress"
    state.likely_error_path = clean_llm_text(state.likely_error_path)
    state.attempt_severity = clean_llm_text(state.attempt_severity) or "unknown"
    state.confidence = clean_llm_text(state.confidence) or "low"

    if state.interaction_mode not in {"assistant", "tutor", "learning"}:
        state.interaction_mode = "tutor"

    return state


print("DEBUG text_utils module loaded")