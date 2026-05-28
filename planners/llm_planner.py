from typing import Tuple, Literal
import json

from core.models import ShortTermTutorState
from core.text_utils import sanitize_state, clean_llm_text
from core.llm_config import client, OPENAI_MODEL
from prompts.system_prompts import TUTOR_SYSTEM_PROMPT, LEARNING_SYSTEM_PROMPT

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

print("DEBUG llm_planner loaded")