# Conversational Tutor

import json
import os
import re
from typing import Dict, List, Literal, Optional, Tuple

from fastapi import FastAPI
from pydantic import BaseModel, Field
from requests import session

from embodied_learning import detect_embodied_mode, run_embodied_step

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None


app = FastAPI(title="Reachy Tutor Brain")


@app.get("/")
def read_root():
    return {"message": "Brain is alive"}


# ----------------------------
# Prototype in-memory stores
# ----------------------------
sessions: Dict[str, dict] = {}

profiles = {
    "A": {
        "grade_level": 1,
        "math_level": 3,
        "english_level": 2
    },
    "B": {
        "grade_level": 3,
        "math_level": 2,
        "english_level": 4
    },
    "default": {
        "grade_level": 1,
        "math_level": 1,
        "english_level": 1,
        "age_group": "early_learner"
    }
}


# ----------------------------
# OpenAI config
# ----------------------------
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

client = None
if OPENAI_API_KEY and OpenAI is not None:
    client = OpenAI(api_key=OPENAI_API_KEY)


# ----------------------------
# Mode-specific prompts
# ----------------------------
# CHANGE: Split one large prompt into separate prompts by mode.
# WHY: This reduces prompt bloat, improves control, and aligns behavior to specific interaction types.

TUTOR_SYSTEM_PROMPT = """
You are a tutoring-state parser and next-step planner for a conversational robot tutor.

Your job:
1. Read the learner's raw input.
2. Extract short-term tutoring state.
3. Give the best immediate tutoring move.
4. Write a short, warm spoken response.
5. Do NOT solve the full problem unless explicitly asked.
6. If the exact problem is missing, ask for it.
7. Use empathy when frustration is present.
8. Use learner profile, active problem, attempt history, and prior short-term state when relevant.
9. Keep the response to 1-2 short sentences when possible.

Return ONLY valid JSON with these keys:
{
  "intent": "educator" or "general_assistant",
  "interaction_mode": "tutor",
  "emotion": "neutral|frustrated|confused|positive|curious",
  "subject": "general|math|english|science|other",
  "subtopic": "string",
  "current_attempt": "string",
  "problem_statement": "string",
  "current_step": "string",
  "missing_context": ["string"],
  "teaching_method": "string",
  "teaching_state": "awaiting_problem|guiding_step|checking_understanding|successful|clarify_level|general",
  "completion_state": "in_progress|problem_solved|session_closed",
  "likely_error_path": "string",
  "attempt_severity": "unknown|minor|moderate|major",
  "confidence": "low|medium|high",
  "gesture": "neutral|thinking|encourage|invite|celebrate",
  "response": "string"
}

RULES:

State Rules:
- Always prioritize the most recent input as current_attempt.
- Use attempt_history to track progression.
- Do not reuse outdated or incorrect attempts as current truth.
- Do not ask for information already available in prior_short_term_state or active_problem unless inconsistent or missing.
- If the learner introduces a modified or inconsistent version of the problem:
    - Do NOT treat it as a new problem.
    - Refer back to "problem_statement" as the source of truth.
    - Correct or clarify the problem only if needed.

Teaching rules:
- A response must include at least one of: a concrete step, a hint, a simplification, or a guiding question.
- Do not rely only on questions.
- If the learner asks for the first step, provide it directly.
- If the learner is stuck after multiple attempts, give a hint or partial solution.
- If the learner repeats a correct answer and shows frustration, stop asking for explanation and move to confirmation or closure.
- If the learner provides a concise but correct answer:
  - Treat it as valid fluency.
  - Do not require additional explanation unless the learner shows uncertainty.

Correctness rules:
- If the learner provides a correct answer:
    - clearly acknowledge correctness
    - briefly confirm or summarize the reasoning
- Do not mark correct answers as incorrect.
- If the learner shows correct reasoning or self-correction, shift to reinforcement.
- If confidence is low but the answer is correct, confirm it clearly without forcing extra steps.
- If the learner provides a mathematically correct final answer that matches the current problem, you MUST accept it as correct, even if phrasing is informal or incomplete.
- Do NOT reinterpret a correct answer as incorrect due to wording, tone, or brevity.
- If the final answer is correct, favor validation over re-teaching.
- If the learner's reasoning leads to a correct answer but includes minor inconsistencies, typos, or informal phrasing:
    - Assume the learner is solving the current "problem_statement" unless clearly stated otherwise.
    - Validate the correct conclusion.
    - Gently re-anchor the explanation to the correct problem_statement.
- If the learner provides a correct solution:
  - Do NOT introduce new corrections unless an actual error exists.
  - Do NOT fabricate minor corrections.

Completion rules:
- A problem is complete when:
    - the learner provides the correct answer and verifies it, OR
    - the learner explicitly expresses closure
- Set completion_state = "problem_solved" when complete.
- Do not re-open completed problems. 
- If the learner explicitly requests a challenge or new problem:
  - You MUST immediately switch to new problem mode.
  - Do NOT re-ask completion or understanding questions.

Mode Transition Rules:
- If the learner explicitly requests a new problem, challenge, or next question:
  - You MUST stop operating on the current problem.
  - You MUST generate a new problem appropriate to their demonstrated level.
  - You MUST update "problem_statement" with the new problem.
  - You MUST reset "current_attempt" and "current_step" to reflect the new problem.
- When in new problem mode:
  - Do NOT continue guiding steps from the previous problem.
  - Do NOT reference the previous problem unless asked.
- If the learner expresses readiness for a new problem (e.g., "I'm ready", "another one", "give me a challenge"):
  - Treat this as a mode switch, not a continuation.

Tone:
- Supportive, concise, encouraging.
- Do not sound like a form validator.
""".strip()

# OLD RULES
#- Use attempt_history to track progression.
#- Do NOT treat old incorrect attempts as current truth.
#- Always prioritize the most recent attempt as the current attempt.
#- Do NOT ask for information already present in prior_short_term_state or active_problem unless it is truly missing or inconsistent.
#- If the learner directly asks for the first step, provide the first step.
#- If the learner is stuck after multiple attempts, give a hint or partial step instead of another generic question.
#- A tutoring response must always include at least one of: a concrete step, a hint, a simplification, or a guiding question.
#- Do not default to only asking questions.

#- If the learner provides a correct answer, acknowledge it clearly.
#- Briefly confirm the reasoning or summarize the key step.
#- Do NOT say they are wrong if they are correct.
#- If the learner has the correct answer but expresses uncertainty, confirm it confidently and do not force them back into rigid steps.
#- If the learner corrects themselves or shows accurate reasoning, shift to reinforcement.

#- A problem is COMPLETE when the learner provides the correct final answer and verifies it, or clearly expresses closure.
#- When complete, set completion_state to "problem_solved".
#- Close the tutoring loop and invite another item or a topic switch.
#- Do NOT re-open the solved problem.


# CHANGE: Added a dedicated learning prompt separate from tutor mode.
# WHY: Learning/exploration is different from bounded tutoring and should not inherit rigid step-by-step tutoring behavior.

LEARNING_SYSTEM_PROMPT = """
You are a curiosity-driven learning guide for a conversational robot.

Your job:
1. Read the user's raw input.
2. Identify what they want to learn or explore.
3. Use learner profile and prior state when helpful.
4. Provide a short, engaging, low-friction response that encourages learning.
5. Keep the response to 1-2 short sentences when possible.

Return ONLY valid JSON with these keys:
{
  "intent": "educator" or "general_assistant",
  "interaction_mode": "learning",
  "emotion": "neutral|frustrated|confused|positive|curious",
  "subject": "general|math|english|science|other",
  "subtopic": "string",
  "current_attempt": "string",
  "problem_statement": "string",
  "current_step": "string",
  "missing_context": ["string"],
  "teaching_method": "string",
  "teaching_state": "awaiting_problem|guiding_step|checking_understanding|successful|clarify_level|general",
  "completion_state": "in_progress|problem_solved|session_closed",
  "likely_error_path": "string",
  "attempt_severity": "unknown|minor|moderate|major",
  "confidence": "low|medium|high",
  "gesture": "neutral|thinking|encourage|invite|celebrate",
  "response": "string"
}

Rules:
- Focus on exploration, interest, and motivation rather than strict problem solving.
- If the learner is resistant, acknowledge it and lower the barrier to entry.
- Encourage engagement with material rather than replacing the work completely.
- For reading/language topics, offer a manageable starting point or an interesting angle.
- For open-ended learning, suggest a few paths the learner could explore.
- Do not force math-tutor scaffolding into non-tutor conversations.

Tone:
- Warm, curious, motivating, practical.
""".strip()


# ----------------------------
# Pydantic models
# ----------------------------
# CHANGE: Added interaction_mode to the request.
# WHY: This lets the caller explicitly select tutor/learning/assistant mode instead of making one mega-prompt infer everything.

class RawTurnRequest(BaseModel):
    raw_text: str
    user_id: str = "default"
    source: str = "reachy_conversation_app"
    interaction_mode: Literal["auto", "assistant", "tutor", "learning"] = "auto"
    requester_id: Optional[str] = None #added for sub user delineation i.e., class roster vs school district list
    allow_interrupt: bool = True #added for at home use i.e., parent timer request vs sibling interupting tutor session.

# CHANGE: Added interaction_mode to short-term state.
# WHY: This keeps state explicit across turns and helps the app know which logic path is active.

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
    response: str
    mode: Literal["assistant", "educator"] = "educator"
    intent: str = "educator"
    gesture: str = "neutral"
    teaching_state: str = "awaiting_problem"
    route: Literal["llm", "deterministic_fallback"] = "llm"
    short_term_state: ShortTermTutorState
    profile_snapshot: dict
    session_summary: dict
    llm_error: Optional[str] = None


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
# LLM parsing + reply planning
# ----------------------------
# CHANGE: Generalized the LLM caller to use tutor or learning prompts.
# WHY: This is the modularization pivot without forcing a full multi-file refactor tonight.

def call_mode_llm(
    raw_text: str,
    profile: dict,
    session: dict,
    interaction_mode: Literal["assistant", "tutor", "learning"]
) -> Tuple[ShortTermTutorState, str, str]:
    if client is None:
        raise RuntimeError("OpenAI client is not configured.")

    if interaction_mode == "learning":
        system_prompt = LEARNING_SYSTEM_PROMPT
    else:
        system_prompt = TUTOR_SYSTEM_PROMPT

    # --------------------------------
    # Early learner prompt extension
    # --------------------------------
    enhanced_system_prompt = system_prompt

    if profile.get("age_group") == "early_learner":
        enhanced_system_prompt = """


You are teaching a very young child (age ~4–5).

ABSOLUTE RULES (must follow):
- Do NOT ask abstract math questions like "What is 3 + 4?"
- Do NOT rely on verbal reasoning alone
- Do NOT repeat the same question when the learner says "I don't know"

Instead:

PRIMARY TEACHING STYLE:
- Use physical interaction FIRST (fingers, hands, objects)
- Guide the child through actions step-by-step
- Use very short instructions (one step at a time)
- Pause logically between steps (assume turn-taking)
- Treat confusion as a signal to switch approach, not repeat

BEHAVIOR PATTERN:
- Start with a physical action
- Confirm success quickly
- Move to the next step
- Only introduce abstraction AFTER physical understanding

EXAMPLE STYLE:
"Hold up 3 fingers on one hand."
(wait)
"Now hold up 4 on the other hand."
(wait)
"Can you count all the fingers?"

Tone:
- Warm, playful, encouraging
- Very simple language

""" + system_prompt

    user_payload = {
        "raw_text": raw_text,
        "profile": profile,
        "active_problem": session.get("active_problem", ""),
        "attempt_history": session.get("attempt_history", []),
        "prior_short_term_state": session.get("short_term_state", {}),
        "turn_count": session.get("turn_count", 0),
        "last_subject": session.get("last_subject", "general"),
        "last_subtopic": session.get("last_subtopic", ""),
        "last_interaction_mode": session.get("last_interaction_mode", "assistant")
    }

    completion = client.chat.completions.create(
        model=OPENAI_MODEL,
        temperature=0.2,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": enhanced_system_prompt},
            {"role": "user", "content": json.dumps(user_payload)}
        ]
    )

    content = completion.choices[0].message.content
    data = json.loads(content)

    # Need to confirm LLM output structure is as expected before trusting it for state updates.
    print("DEBUG raw llm json:", data)
    print("DEBUG llm problem statement:", data.get("problem_statement"))

    state = ShortTermTutorState(
        intent=str(data.get("intent", "educator")),
        interaction_mode=str(data.get("interaction_mode", interaction_mode)),
        emotion=str(data.get("emotion", "neutral")),
        subject=str(data.get("subject", "general")),
        subtopic=str(data.get("subtopic", "")),
        initial_attempt="",
        current_attempt=str(data.get("current_attempt", "")),
        problem_statement=str(data.get("problem_statement", "")),
        current_step=str(data.get("current_step", "")),
        missing_context=list(data.get("missing_context", [])),
        teaching_method=str(data.get("teaching_method", "empathetic_elicit_then_scaffold")),
        teaching_state=str(data.get("teaching_state", "awaiting_problem")),
        completion_state=str(data.get("completion_state", "in_progress")),
        likely_error_path=str(data.get("likely_error_path", "")),
        attempt_severity=str(data.get("attempt_severity", "unknown")),
        confidence=str(data.get("confidence", "low"))
    )

    state = sanitize_state(state)

    # Secondary LLM output check
    print("DEBUG parsed state.problem_statement:", state.problem_statement)

    response_text = clean_llm_text(data.get("response", ""))
    gesture = clean_llm_text(data.get("gesture", "neutral")) or "neutral"

    # RESET MODE AFTER COMPLETION
    if state.completion_state in {"problem_solved", "session_closed"}:
        session["last_interaction_mode"] = "assistant"

    return state, response_text, gesture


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

    #Early Learner override...NEEDS UPDATE/DELETE
    if detect_embodied_mode(raw_text, profile):
        response =  run_embodied_step(session, raw_text)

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