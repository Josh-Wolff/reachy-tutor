# core/profiles.py

profiles = {
    "default": {
        "age_group": "early_learner",
        "grade_level": 1,
        "math_level": 1,
        "english_level": 1,
    }
}

def get_profile(user_id: str) -> dict:
    return profiles.get(user_id, profiles["default"])

print("DEBUG profiles module loaded")