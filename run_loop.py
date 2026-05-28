import requests

API_URL = "http://127.0.0.1:8000/ask"
USER_ID = "default"

print("🚀 Tutor loop started (type 'exit' to quit)")
print("Use format: u1: message  (to simulate different users)\n")

while True:
    user_input = input("You: ")

    if user_input.lower() == "exit":
        break

    # --------------------------------
    # SIMPLE USER PREFIX PARSER
    # --------------------------------
    requester_id = USER_ID
    user_id = USER_ID
    raw_text = user_input

    if ":" in user_input:
        prefix, remainder = user_input.split(":", 1)
        requester_id = prefix.strip()
        user_id = requester_id # Irritating little bug...update later to support separate user/requester ids
        raw_text = remainder.strip()

    payload = {
        "raw_text": raw_text,
        "user_id": user_id, #same issue as above...simplify later. While dynamic, it's incredibly redundant.
        "requester_id": requester_id
    }

    try:
        response = requests.post(API_URL, json=payload)
        data = response.json()

        print("\nTutor:", data["response"])
        print("Gesture:", data["gesture"])
        print("State:", data["teaching_state"])
        print("Route:", data["route"])
        print()

    except Exception as e:
        print("Error:", str(e))