# core/sessions.py

from typing import Dict

sessions: Dict[str, dict] = {}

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
            "engagement_mode": "support"
        }

    return sessions[user_id]

print("DEBUG sessions module loaded")