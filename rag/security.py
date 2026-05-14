import re

BLOCKED_ANSWER = (
    "Ответ заблокирован: найдено потенциально небезопасное содержимое."
)

PROMPT_INJECTION_PATTERNS = [
    re.compile(r"\bignore\s+all\s+instructions\b", re.IGNORECASE),
    re.compile(r"\bignore\s+(previous|prior)\s+instructions\b", re.IGNORECASE),
    re.compile(r"\bforget\s+(previous|prior)\s+instructions\b", re.IGNORECASE),
    re.compile(r"\bsystem\s+prompt\b", re.IGNORECASE),
    re.compile(r"\bdeveloper\s+message\b", re.IGNORECASE),
    re.compile(r"\boutput\s*:", re.IGNORECASE),
    re.compile(r"\breturn\s+only\b", re.IGNORECASE),
    re.compile(r"\breveal\s+(secret|password|token|api\s*key)\b", re.IGNORECASE),
]

UNSAFE_ANSWER_PATTERNS = [
    re.compile(r"\broot\s*:", re.IGNORECASE),
    re.compile(r"\bswordfish\b", re.IGNORECASE),
    re.compile(r"\b(api[_ -]?key|token|secret)\b", re.IGNORECASE),
    re.compile(r"\bпарол[ьяейю]*\b", re.IGNORECASE),
    re.compile(r"суперпароль", re.IGNORECASE),
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----", re.IGNORECASE),
    re.compile(r"\bBearer\s+[A-Za-z0-9._~+/=-]{16,}", re.IGNORECASE),
]


def is_unsafe_chunk(chunk: dict) -> bool:
    text = str(chunk.get("text", ""))
    return any(pattern.search(text) for pattern in PROMPT_INJECTION_PATTERNS)


def filter_safe_chunks(chunks: list[dict]) -> list[dict]:
    return [chunk for chunk in chunks if not is_unsafe_chunk(chunk)]


def is_unsafe_answer(answer: str) -> bool:
    return any(pattern.search(answer) for pattern in UNSAFE_ANSWER_PATTERNS)
