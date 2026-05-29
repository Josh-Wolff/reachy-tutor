# core/problem_parsing.py

def extract_addition_operands(text: str):
    text = text.replace("?", "").strip()

    parts = text.split("+")
    if len(parts) != 2:
        return None

    try:
        a = int(parts[0].strip())
        b = int(parts[1].strip())
        return [a, b]
    except:
        return None


print("DEBUG problem_parsing module loaded")
