# planners/embodied_learning.py

def detect_embodied_mode(raw_text: str, profile: dict) -> bool:
    if profile.get("age_group") != "early_learner":
        return False

    text = raw_text.lower()

    if any(op in text for op in ["+", "plus", "add"]):
        return True

    return False


def run_embodied_step(session: dict, raw_text: str) -> dict:
    """
    Deterministic step-based interaction for early learners.
    Returns a flat planner response dict.
    """

    if "embodied_step" not in session or session["embodied_step"] is None:
        session["embodied_step"] = 1
        session["active_problem"] = raw_text

    step = session["embodied_step"]
    print("DEBUG embodied_step:", step)

    if step == 1:
        session["embodied_step"] = 2
        return {
            "response": "Let’s use our hands! Can you hold up fingers for the first number?",
            "gesture": "invite",
            "teaching_state": "guiding_step",
            "intent": "educator",
            "interaction_mode": "tutor",
            "subject": "",
            "subtopic": ""
        }

    elif step == 2:
        session["embodied_step"] = 3
        return {
            "response": "Now hold up fingers for the second number!",
            "gesture": "invite",
            "teaching_state": "guiding_step",
            "intent": "educator",
            "interaction_mode": "tutor",
            "subject": "",
            "subtopic": ""
        }

    elif step == 3:
        session["embodied_step"] = 4
        return {
            "response": "Now count all your fingers together!",
            "gesture": "invite",
            "teaching_state": "guiding_step",
            "intent": "educator",
            "interaction_mode": "tutor",
            "subject": "",
            "subtopic": ""
        }

    elif step == 4:
        session["embodied_step"] = None
        return {
            "response": "Nice job! That’s how we add them together.",
            "gesture": "celebrate",
            "teaching_state": "successful",
            "intent": "educator",
            "interaction_mode": "tutor",
            "subject": "",
            "subtopic": ""
        }

    return {
        "response": "Let’s try that together again.",
        "gesture": "encourage",
        "teaching_state": "guiding_step",
        "intent": "educator",
        "interaction_mode": "tutor",
        "subject": "",
        "subtopic": ""
    }


print("DEBUG embodied_learning module loaded")
