# planners/embodied_learning.py

def detect_embodied_mode(raw_text: str, profile: dict) -> bool:
    if profile.get("age_group") != "early_learner":
        return False

    text = raw_text.lower()

    if any(op in text for op in ["+", "plus", "add"]):
        return True

    return False


def run_embodied_step(session: dict, raw_text: str) -> str:
    """
    Deterministic step-based interaction for early learners.
    """

    if "embodied_step" not in session or session["embodied_step"] is None:
        session["embodied_step"] = 1
        session["active_problem"] = raw_text

    step = session["embodied_step"]

    if step == 1:
        session["embodied_step"] = 2
        return "Let’s use our hands! Can you hold up fingers for the first number?"

    elif step == 2:
        session["embodied_step"] = 3
        return "Now hold up fingers for the second number!"

    elif step == 3:
        session["embodied_step"] = 4
        return "Now count all your fingers together!"

    elif step == 4:
        session["embodied_step"] = None
        return "Nice job! That’s how we add them."

    return "Let’s try that again together."


print("DEBUG embodied_learning module loaded")
