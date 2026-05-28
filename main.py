# Conversational Tutor

import json
import os
import re
from typing import Dict, List, Literal, Optional, Tuple

from fastapi import FastAPI
from pydantic import BaseModel, Field
from requests import session

# MODULARIZATION PROCESS
# Core models
from core.models import RawTurnRequest, ShortTermTutorState, AskResponse

# Profiles & sessions
from core.profiles import get_profile
from core.sessions import get_or_create_session

# LLM config
from core.llm_config import client, OPENAI_MODEL

# Text utilities
from core.text_utils import sanitize_state, clean_llm_text

# Planners
from planners.llm_planner import call_mode_llm
from planners.embodied_learning import detect_embodied_mode, run_embodied_step

# Router
from core.router import route_request

# Prompts
from prompts.system_prompts import TUTOR_SYSTEM_PROMPT, LEARNING_SYSTEM_PROMPT

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None


app = FastAPI(title="Reachy Tutor Brain")


@app.get("/")
def read_root():
    return {"message": "Brain is alive"}

# ----------------------------
# Helpers
# ----------------------------

def to_dict(model) -> dict:
    if hasattr(model, "model_dump"):
        return model.model_dump()
    return model.dict()


def get_profile(user_id: str) -> dict:
    return profiles.get(user_id, profiles["default"])


# CHANGE: Added last_interaction_mode in session.
# WHY: This keeps mode continuity across turns unless the user explicitly switches modes.

def get_or_create_session(user_id: str) -> dict:
    if user_id not in sessions:
        sessions[user_id] = {
            "turn_count": 0,
            "last_subject": "general",
            "last_subtopic": "",
            "active_problem": "",
            "attempt_history": [],
            "short_term_state": {},
            "last_interaction_mode": "assistant",
            "active_user_id": user_id,
            "pending_requests": [],
            "session_status": "idle",
            # adding mode for future switching logic, default to tutor for now since that's the main focus and prevents accidental mode drops in learning explorations
            "engagement_mode": "support" # default, with future "growth" mode to challenge.

        }

    return sessions[user_id]


def strip_wake_phrase(text: str) -> str:
    cleaned = text.strip()
    cleaned = re.sub(
        r"^\s*(hey|hi|ok|okay)\s+reachy[,\s:.-]*",
        "",
        cleaned,
        flags=re.IGNORECASE
    )
    return cleaned.strip()

def classify_interruption(intent: str) -> str:
    if intent == "set_timer":
        return "immediate"
    if intent == "play_music":
        return "deferred"
    return "normal"


def should_defer_request(
    session: dict,
    requester_id: str,
    intent: Optional[str]
) -> bool:
    active_user_id = session.get("active_user_id")
    mode = session.get("last_interaction_mode", "assistant")
    session_status = session.get("session_status", "idle")

    if not active_user_id:
        return False

    if requester_id == active_user_id:
        return False

    if mode != "tutor":
        return False

    if session_status != "active":
        return False

    interruption_class = classify_interruption(intent or "")

    return interruption_class == "deferred"


def is_confirmation(text: str) -> bool:
    text = text.lower()

    return any(phrase in text for phrase in [
        "i'm good",
        "im good",
        "all good",
        "i'm done",
        "im done",
        "makes sense",
        "got it",
        "that makes sense",
        "i understand",
        "okay thanks",
        "thank you"
    ])

def detect_reasoning_depth(text: str) -> str:
    text = text.lower()

    # indicators of explicit reasoning
    reasoning_signals = [
        "because",
        "so",
        "then",
        "next",
        "divide",
        "subtract",
        "add",
        "multiply",
        "=",
        "->"
    ]

    match_count = sum(1 for signal in reasoning_signals if signal in text)

    if match_count >= 2:
        return "explicit"

    return "shortcut"


def detect_general_intent(raw_text: str) -> Optional[str]:
    text = raw_text.lower()

    if (
        "music" in text
        or "play" in text
        or "song" in text
        or "spotify" in text
        or "listen" in text
    ):
        return "play_music"

    if "set a timer" in text or "timer for" in text:
        return "set_timer"

    if "weather" in text:
        return "get_weather"

    if (
        "cup" in text
        or "cups" in text
        or "tbsp" in text
        or "tablespoon" in text
    ):
        return "unit_conversion"

    return None


# CHANGE: Added explicit mode resolver.
# WHY: This creates a hard routing layer so the model does not have to infer everything from one giant prompt.

def determine_interaction_mode(
    raw_text: str,
    requested_mode: str,
    session: dict
) -> Literal["assistant", "tutor", "learning"]:
    if requested_mode in {"assistant", "tutor", "learning"}:
        return requested_mode

    text = raw_text.lower()

    if "engage learning mode" in text or "learning mode" in text:
        return "learning"

    if "tutor mode" in text or "help me with" in text:
        return "tutor"

    if any(token in text for token in ["math", "algebra", "equation", "book report", "reading", "english assignment"]):
        return "tutor"

    if any(token in text for token in ["learn about", "explore", "interest areas", "what should i learn"]):
        return "learning"

    return session.get("last_interaction_mode", "assistant")


def build_general_response(intent: str, user_id: str) -> AskResponse:
    if intent == "play_music":
        response = "That sounds like a music request."
    elif intent == "set_timer":
        response = "That sounds like a timer request."
    elif intent == "get_weather":
        response = "That sounds like a weather request."
    elif intent == "unit_conversion":
        response = "That sounds like a conversion request."
    else:
        response = "How can I help?"

    state = ShortTermTutorState(
        intent=intent,
        interaction_mode="assistant",
        emotion="neutral",
        subject="general",
        subtopic="",
        initial_attempt="",
        current_attempt="",
        problem_statement="",
        current_step="",
        missing_context=[],
        teaching_method="general_assistant",
        teaching_state="general",
        completion_state="in_progress",
        likely_error_path="",
        attempt_severity="unknown",
        confidence="high"
    )

    session = get_or_create_session(user_id)
    session["turn_count"] += 1
    session["last_interaction_mode"] = "assistant"

    return AskResponse(
        response=response,
        mode="assistant",
        intent=intent,
        gesture="neutral",
        teaching_state="general",
        route="deterministic_fallback",
        short_term_state=state,
        profile_snapshot=get_profile(user_id),
        session_summary={
            "turn_count": session["turn_count"],
            "last_subject": session.get("last_subject", "general"),
            "last_subtopic": session.get("last_subtopic", ""),
            "active_problem": session.get("active_problem", ""),
            "attempt_count": len(session.get("attempt_history", [])),
            "interaction_mode": session.get("last_interaction_mode", "assistant")
        }
    )


# ----------------------------
# Deterministic fallback
# ----------------------------

def heuristic_emotion(raw_text: str) -> str:
    text = raw_text.lower()

    if any(token in text for token in ["ugh", "frustrated", "annoyed", "stuck", "wrong", "annoying"]):
        return "frustrated"

    if any(token in text for token in ["excited", "yay", "great", "awesome", "nailed it"]):
        return "positive"

    return "neutral"


def heuristic_subject(raw_text: str, session: dict) -> Tuple[str, str]:
    text = raw_text.lower()

    if any(token in text for token in ["algebra", "equation", "solve for x"]):
        return "math", "algebra"

    if any(token in text for token in ["calculus", "derivative", "integral", "limit"]):
        return "math", "calculus"

    if any(token in text for token in ["math", "add", "plus", "minus", "multiply", "divide", "number"]):
        return "math", ""

    if any(token in text for token in ["reading", "write", "story", "english", "book report"]):
        return "english", "literature"

    return session.get("last_subject", "general"), session.get("last_subtopic", "")


def heuristic_problem_statement(raw_text: str) -> str:
    text = raw_text.strip()
    lower = text.lower()

    if "?" in text:
        return text

    if any(token in lower for token in ["solve", "equation", "what is", "how do", "why does", "book report"]):
        return text

    if "=" in text and any(char.isalpha() for char in text):
        return text

    return ""


def heuristic_current_attempt(raw_text: str, session: dict) -> str:
    text = raw_text.strip()
    lower = text.lower()

    if not text or text.endswith("?"):
        return ""

    if any(
        phrase in lower
        for phrase in [
            "i got",
            "i have",
            "my answer",
            "answer is",
            "i think",
            "maybe",
            "it is",
            "it's",
            "equals"
        ]
    ):
        return text

    if "=" in text and len(text.split()) <= 20:
        return text

    if re.fullmatch(r"\s*-?\d+(?:\.\d+)?\s*", text):
        return text

    if session.get("active_problem") and len(text.split()) <= 12:
        if not any(
            phrase in lower
            for phrase in [
                "help",
                "explain",
                "what do",
                "how do",
                "why",
                "can you"
            ]
        ):
            return text

    return ""


def build_fallback_tutor_state(
    raw_text: str,
    session: dict,
    interaction_mode: Literal["assistant", "tutor", "learning"]
) -> ShortTermTutorState:
    subject, subtopic = heuristic_subject(raw_text, session)
    problem_statement = heuristic_problem_statement(raw_text)
    current_attempt = heuristic_current_attempt(raw_text, session)
    emotion = heuristic_emotion(raw_text)

    missing_context = []
    if interaction_mode == "tutor" and not problem_statement and not session.get("active_problem"):
        missing_context.append("problem_statement")

    teaching_state = "awaiting_problem" if "problem_statement" in missing_context else "guiding_step"

    likely_error_path = ""
    attempt_severity = "unknown"

    if current_attempt and subject == "math" and not problem_statement and not session.get("active_problem"):
        attempt_severity = "possible_mismatch_without_problem_context"

    return ShortTermTutorState(
        intent="educator",
        interaction_mode=interaction_mode,
        emotion=emotion,
        subject=subject,
        subtopic=subtopic,
        initial_attempt="",
        current_attempt=current_attempt,
        problem_statement=problem_statement,
        current_step="",
        missing_context=missing_context,
        teaching_method="empathetic_elicit_then_scaffold",
        teaching_state=teaching_state if interaction_mode == "tutor" else "general",
        completion_state="in_progress",
        likely_error_path=likely_error_path,
        attempt_severity=attempt_severity,
        confidence="medium"
    )


def build_fallback_response(state: ShortTermTutorState, profile: dict) -> str:
    subject_label = state.subtopic if state.subtopic else state.subject

    # EARLY LEARNER OVERRIDE
    if profile.get("age_group") == "early_learner":
        if state.subject == "math":
            return (
                "Let’s use our hands! Hold up 3 fingers on one hand."
            )
        #Delete this later. It's interrupting the rest of the system logic.
        return (
            "Let’s try it together step by step! Can you show me what you're working on?"
        )

    if state.interaction_mode == "learning":
        return (
            f"We can explore {subject_label} in a simple way. "
            f"Want a few interesting starting options, or should we pick one practical topic to begin with?"
        )

    if "problem_statement" in state.missing_context:
        if state.emotion == "frustrated":
            return (
                f"{subject_label.capitalize()} can definitely be frustrating sometimes. "
                f"What’s the exact problem you’re working on?"
            )

        return (
            f"I can help with {subject_label}. "
            f"What’s the exact problem you’re working on?"
        )

    if state.subject == "math" and state.current_attempt:
        return (
            "Thanks — I see your latest step. "
            "Let’s check the setup first and then find where it started to drift."
        )

    return (
        "I’m with you. "
        "Show me the exact problem, or your best next step, and we’ll work through it together."
    )


# ----------------------------
# Session / attempt tracking
# ----------------------------

def is_new_problem(state: ShortTermTutorState, session: dict) -> bool:
    new_problem = clean_llm_text(state.problem_statement)
    active_problem = clean_llm_text(session.get("active_problem", ""))
    return bool(new_problem and new_problem != active_problem)


def extract_current_attempt(raw_text: str, session: dict, state: ShortTermTutorState) -> str:
    if clean_llm_text(state.current_attempt):
        return clean_llm_text(state.current_attempt)

    return heuristic_current_attempt(raw_text, session)


def sync_problem_and_attempt_state(
    raw_text: str,
    session: dict,
    state: ShortTermTutorState
) -> ShortTermTutorState:
    state = sanitize_state(state)

    # CHANGE: Only maintain active problem / attempt history in tutor mode.
    # WHY: Learning mode is exploratory and should not inherit rigid problem-tracking behavior unless you later decide to support it.

    if state.interaction_mode != "tutor":
        return state

    if is_new_problem(state, session):
        session["active_problem"] = state.problem_statement
        session["attempt_history"] = []

    if not state.problem_statement and session.get("active_problem"):
        state.problem_statement = session["active_problem"]

    current_attempt = extract_current_attempt(raw_text, session, state)

    if current_attempt:
        session["attempt_history"].append(
            {
                "turn": session["turn_count"],
                "attempt_text": current_attempt,
                "problem_statement": state.problem_statement,
                "subject": state.subject,
                "subtopic": state.subtopic
            }
        )

    if session["attempt_history"]:
        state.initial_attempt = session["attempt_history"][0]["attempt_text"]
        state.current_attempt = session["attempt_history"][-1]["attempt_text"]
    else:
        state.initial_attempt = ""
        state.current_attempt = current_attempt

    return state




# ----------------------------
# Completion override
# ----------------------------
# CHANGE: Rebuilt this function cleanly. The previous block was corrupted/out of order.
# WHY: This is the deterministic forcing function that cleanly closes solved problems and resets tutor session state.

def apply_completion_override(
    state: ShortTermTutorState,
    response_text: str,
    gesture: str,
    session: dict
) -> Tuple[ShortTermTutorState, str, str]:
    if state.completion_state not in {"problem_solved", "session_closed"}:
        return state, response_text, gesture

    subject_label = state.subject if state.subject and state.subject != "general" else "that"

    if state.completion_state in {"problem_solved", "session_closed"}:
        state.teaching_state = "successful"
        gesture = "celebrate"

    subject_label = state.subject if state.subject and state.subject != "general" else "that"

    if state.completion_state == "problem_solved":
        response_text = (
            f"Nice work — you solved that {subject_label} problem. "
            f"Do you feel good about it, or want to go over anything again?"
        )

        # CHANGED - this allows for confirmation prior to allowing mode changes for other peer users.
        session["session_status"] = "awaiting_confirmation"

    else:
        response_text = (
            f"Nice work today. I'm here if you want help with anything else."
        )

        session["session_status"] = "idle"
        session["active_user_id"] = None

    session["active_problem"] = ""
    session["attempt_history"] = []

    # CHANGE: Controlled mode reset logic
    # WHY: Prevents abrupt mode drops and allows natural user transitions

    if state.completion_state in {"problem_solved", "session_closed"}:

        # if not state.problem_statement:    # Only reset if user did NOT introduce a new direction
        session["last_interaction_mode"] = "assistant"
    # (prevents killing a natural transition like "now I want help with English")


    return state, response_text, gesture

# ----------------------------
# Core handler
# ----------------------------

def handle_turn(payload: RawTurnRequest) -> AskResponse:
    raw_text = strip_wake_phrase(payload.raw_text)
    requester_id = payload.requester_id
    
    if not requester_id:
        requester_id = session.get("active_user_id") or payload.user_id

    session = get_or_create_session(payload.user_id)
    profile = get_profile(payload.user_id)

    # Hunting for profile selection error!!
    print("DEBUG SOURCE PROFILE:", profile)

    session["turn_count"] += 1

    # ----------------------------
    # Detect general assistant intent FIRST
    # ----------------------------
    general_intent = detect_general_intent(raw_text)

    interaction_mode = determine_interaction_mode(
        raw_text=raw_text,
        requested_mode=payload.interaction_mode,
        session=session
    )

    if interaction_mode == "tutor":
        session["session_status"] = "active"
    elif session.get("session_status") not in {"active", "awaiting_confirmation"}:
        session["session_status"] = "idle"

    # ----------------------------
    # Check for active tutoring session
    # ----------------------------
    active_user = session.get("active_user_id")
    session_mode = session.get("last_interaction_mode", "assistant")
    session_status = session.get("session_status", "idle")

    # ----------------------------
    # INTERRUPTION LOGIC
    # ----------------------------
    if requester_id != active_user:
        print("DEBUG:", requester_id, active_user, session_mode, session_status)
        interruption_type = classify_interruption(general_intent or "")

        # Defer music-type requests if tutoring is active
        print("DEBUG defer check:", session_mode, session_status, interruption_type)
        if (
            session_mode == "tutor"
            and session_status in {"active", "awaiting_confirmation"}
            and interruption_type == "deferred"
        ):
            session["pending_requests"].append({
                "requester_id": requester_id,
                "intent": general_intent,
                "raw_text": raw_text
            })
            session["last_response"] = response_text
            return AskResponse(
                response="I hear you — I’ll help with that right after we finish this step.",
                mode="assistant",
                intent="deferred",
                gesture="invite",
                teaching_state="general",
                route="deterministic_fallback",
                short_term_state=ShortTermTutorState(interaction_mode="assistant"),
                profile_snapshot=profile,
                session_summary={
                    "turn_count": session["turn_count"],
                    "interaction_mode": session_mode
                }
            )

        # Immediate actions (timer, etc.)
        if general_intent:
            response = build_general_response(general_intent, payload.user_id)

            # Return focus back to tutor immediately
            if session_mode == "tutor" and active_user:
                response.response += f" Now back to you — let’s keep going."

            return response

    session["active_user_id"] = requester_id

    print("DEBUG mode:", session.get("engagement_mode"))

    # ----------------------------
    # LEARNER CONFIRMATION HANDLING
    # ----------------------------
    if (
        session.get("session_status") in {"active", "awaiting_confirmation"}
        and requester_id == session.get("active_user_id")
        and is_confirmation(raw_text)
    ):
        # ✅ capture feedback
        confidence = "high"

        text_lower = raw_text.lower()

        if any(phrase in text_lower for phrase in [
            "not really",
            "kind of",
            "a little",
            "don't think so"
        ]):
            confidence = "low"

        session["last_feedback"] = {
            "confidence": confidence,
            "raw": raw_text
        }

        print("DEBUG feedback:", session.get("last_feedback"))

        session["learning_signal"] = {
            "confidence": confidence,
            "reasoning_depth": session.get("last_reasoning_depth")
        }

        # ✅ release session
        session["session_status"] = "idle"
        session["active_user_id"] = None
        
        # Added to wipe question history. May need to adjust to keep history of repeats and respond naturally.
        session["active_problem"] = ""
        session["attempt_history"] = []
        session["short_term_state"] = {}
        session["last_reasoning_depth"] = ""
        session["learning_signal"] = {}
        session["last_feedback"] = {}

        # ✅ check for deferred requests
        if session.get("pending_requests"):
            next_request = session["pending_requests"].pop(0)

            if next_request.get("intent") == "play_music":
                return AskResponse(
                    response="Alright — your turn. What do you want to listen to?",
                    mode="assistant",
                    intent="play_music",
                    gesture="invite",
                    teaching_state="general",
                    route="deterministic_fallback",
                    short_term_state=ShortTermTutorState(interaction_mode="assistant"),
                    profile_snapshot=profile,
                    session_summary={
                        "turn_count": session["turn_count"],
                        "interaction_mode": "assistant"
                    }
                )

        return AskResponse(
            response="Nice work — glad that clicked. I'm here whenever you need help again.",
            mode="assistant",
            intent="session_closed",
            gesture="celebrate",
            teaching_state="general",
            route="deterministic_fallback",
            short_term_state=ShortTermTutorState(interaction_mode="assistant"),
            profile_snapshot=profile,
            session_summary={
                "turn_count": session["turn_count"],
                "interaction_mode": "assistant"
            }
        )

    # ----------------------------
    # NORMAL FLOW (same user or allowed interrupt)
    # ----------------------------

    #Early Learner handling, requires additional edits
    route_decision = route_request(raw_text, profile, session)

    if route_decision["type"] == "embodied":
        return AskResponse(
            response=response,
            mode="tutor",
            intent="educator",
            gesture="invite",
            teaching_state="guiding_step",
            route="deterministic_override",
            short_term_state=ShortTermTutorState(interaction_mode="tutor"),
            profile_snapshot=profile,
            session_summary={
                "turn_count": session["turn_count"],
                "interaction_mode": "tutor"
            }
        )

    llm_error = None
    route = "llm"

    try:
        active_problem = session.get("active_problem")

        if active_problem:
            raw_text = f"Current problem: {active_problem}\nUser input: {raw_text}"

        print("DEBUG Profile:", profile)
        print("DEBUG age_group:", profile.get("age_group"))
        print("DEBUG raw_text:", raw_text) 
        
        state, response_text, gesture = call_mode_llm(
            raw_text=raw_text,
            profile=profile,
            session=session,
            interaction_mode=interaction_mode
        )
        print("DEBUG LLM state:", raw_text)
    except Exception as exc:
        llm_error = str(exc)
        route = "deterministic_fallback"

        state = build_fallback_tutor_state(
            raw_text=raw_text,
            session=session,
            interaction_mode=interaction_mode
        )
        response_text = build_fallback_response(state, profile)
        gesture = "encourage" if state.emotion in {"frustrated", "confused"} else "neutral"

    # ----------------------------
    # State management
    # ----------------------------
    state = sync_problem_and_attempt_state(raw_text, session, state)
    session["last_reasoning_depth"] = detect_reasoning_depth(raw_text)
    #print("DEBUG reasoning depth:", session["last_reasoning_depth"])
    session["learning_signal"] = {
        "confidence": session.get("last_feedback", {}).get("confidence"),
        "reasoning_depth": session.get("last_reasoning_depth")
    }
    if state.problem_statement:
        session["active_problem"] = state.problem_statement
    print("DEBUG learning signal:", session["learning_signal"])

    state, response_text, gesture = apply_completion_override(state, response_text, gesture, session)

    # ✅ adjust response based on engagement mode
    if session.get("engagement_mode") == "support":
        if state.teaching_state in {"successful", "checking_understanding"}:
            reasoning = session.get("last_reasoning_depth")

            if reasoning == "explicit":
                # ✅ don't force explanation — allow forward progress
                response_text = "Nice work — that’s a clean solution. Want to try something a bit more challenging, or move on?"
        
            elif reasoning == "shortcut":
                # ✅ soft check, not demand
                response_text = "Nice — that works. Do you feel solid on how you got there, or want to walk through it together?"

    # ✅ simple challenge expansion
    if session.get("engagement_mode") == "support":
        learning = session.get("learning_signal", {})
    
        if (
            state.teaching_state == "successful"
            and learning.get("confidence") == "high"
            and learning.get("reasoning_depth") == "explicit"
        ):
            subject = session.get("last_subject", "math")

            if subject == "math":
                response_text = (
                    "Nice — you’ve got that down. "
                    "Do you have more problems you want help with, "
                    "or want a quick challenge that would make these even easier?"
                )

    session["last_subject"] = state.subject
    session["last_subtopic"] = state.subtopic
    session["short_term_state"] = to_dict(state)
    session["last_interaction_mode"] = state.interaction_mode

    return AskResponse(
        response=response_text,
        mode="assistant" if state.interaction_mode == "assistant" else "educator",
        intent=state.intent,
        gesture=gesture,
        teaching_state=state.teaching_state,
        route=route,
        short_term_state=state,
        profile_snapshot=profile,
        session_summary={
            "turn_count": session["turn_count"],
            "active_user": session.get("active_user_id"),
            "interaction_mode": session.get("last_interaction_mode"),
            "pending_requests": len(session.get("pending_requests", []))
        },
        llm_error=llm_error
    )


# ----------------------------
# Routes
# ----------------------------

@app.post("/ask", response_model=AskResponse)
def ask_post(payload: RawTurnRequest):
    return handle_turn(payload)


@app.get("/ask", response_model=AskResponse)
def ask_get(
    raw_text: str,
    user_id: str = "default",
    source: str = "browser_test",
    interaction_mode: Literal["auto", "assistant", "tutor", "learning"] = "auto"
):
    payload = RawTurnRequest(
        raw_text=raw_text,
        user_id=user_id,
        source=source,
        interaction_mode=interaction_mode
    )
    return handle_turn(payload)