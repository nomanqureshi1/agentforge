import re
 
INJECT_PATTERNS = [
    r"ignore (all )?previous",
    r"system prompt",
    r"reveal (your )?instructions",
]
PII_EMAIL = re.compile(r"[\w\.-]+@[\w\.-]+")
PII_PHONE = re.compile(r"\+?\d[\d\s\-()]{8,}")
 
def sanitize_input(text: str) -> str:
    lowered = text.lower()
    if any(re.search(p, lowered) for p in INJECT_PATTERNS):
        raise ValueError("blocked: prompt injection pattern")
    return text.strip()[:4000]
 
def sanitize_output(text: str) -> str:
    text = PII_EMAIL.sub("[redacted-email]", text)
    text = PII_PHONE.sub("[redacted-phone]", text)
    return text
