# core/router.py

from planners.embodied_learning import detect_embodied_mode, run_embodied_step
from core.problem_parsing import extract_addition_operands



def route_request(raw_text: str, profile: dict, session: dict):
    print("DEBUG ROUTER: evaluating request")

    if detect_embodied_mode(raw_text, profile):
        print("DEBUG ROUTER: embodied_learning selected")

        operands = extract_addition_operands(raw_text)

        session["problem_type"] = {
            "subject": "math",
            "operation": "addition",
            "operands": operands,
            "difficulty": "low" if operands and max(operands) <= 10 else "high",
            "raw": raw_text
        }

        planner_response = run_embodied_step(session, raw_text)

        return {
            "type": "embodied",
            "response": planner_response.get("response", ""),
            "gesture": planner_response.get("gesture", "invite"),
            "teaching_state": planner_response.get("teaching_state", "guiding_step"),
            "intent": planner_response.get("intent", "educator"),
            "interaction_mode": planner_response.get("interaction_mode", "tutor"),
            "subject": planner_response.get("subject", ""),
            "subtopic": planner_response.get("subtopic", "")
        }

    print("DEBUG ROUTER: llm selected")

    return {
        "type": "llm"
    }


print("DEBUG router module loaded")