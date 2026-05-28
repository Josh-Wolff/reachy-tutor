# core/router.py

from planners.embodied_learning import detect_embodied_mode, run_embodied_step


def route_request(raw_text: str, profile: dict, session: dict):
    """
    Core routing function.

    Determines which system path should process the request.
    """

    print("DEBUG ROUTER: evaluating request")

    # Early learner → embodied learning
    if detect_embodied_mode(raw_text, profile):
        print("DEBUG ROUTER: embodied_learning selected")

        response = run_embodied_step(session, raw_text)

        return {
            "type": "embodied",
            "response": response
        }

    # Default → LLM planner
    print("DEBUG ROUTER: llm selected")

    return {
        "type": "llm"
    }


print("DEBUG router module loaded")