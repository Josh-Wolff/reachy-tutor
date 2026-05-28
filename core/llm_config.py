# core/llm_config.py

import os

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

# ✅ ALWAYS define client (no conditional gaps)
client = None

if OPENAI_API_KEY and OpenAI is not None:
    try:
        client = OpenAI(api_key=OPENAI_API_KEY)
    except Exception as e:
        print("DEBUG: Failed to initialize OpenAI client:", e)

print("DEBUG llm_config module loaded")
print("DEBUG OPENAI_MODEL:", OPENAI_MODEL)
print("DEBUG client initialized:", client is not None)