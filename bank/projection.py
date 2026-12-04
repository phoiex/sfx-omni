import re
from language import classify_answer
NUMBER = r"\d+(?:\.\d+)?"
UNIT = r"(?:milliseconds?|msecs?|ms|seconds?|secs?|s)\b"
CLOCK = r"\d{1,3}:[0-5]\d(?:\.\d+)?"
POINT = rf"(?:{NUMBER}\s*{UNIT}|{CLOCK})"
FIRST = rf"(?:{CLOCK}|{NUMBER}(?:\s*{UNIT})?)"
MARK = rf"(?:the\s+)?{NUMBER}(?:-|\s+)(?:milli)?second\s+mark\b"
LOCATOR = re.compile(
    rf"^\s*(?:at\s+(?:(?:about|around|approximately)\s+)?(?:{MARK}|{POINT})"
    rf"|from\s+{FIRST}\s+to\s+{POINT}|between\s+{FIRST}\s+and\s+{POINT})"
    r"(?:\s*[,;:，：]\s*|\s*[–—]\s*|\s*-\s+|\.\s+|\s*[.!?]?\s*$|\s+(?=(?:the|he|she|they|it|there|no)\b))",
    re.IGNORECASE,
)


def project(raw):
    rest = raw
    while match := LOCATOR.match(rest):
        rest = rest[match.end():]
    route, query = classify_answer(rest)
    return {"raw_text": raw, "routing": route, "query_en": query,
            "removed_clock_prefix": raw[:len(raw) - len(rest)]}


def from_prediction(row):
    actual = row.get("actual", row)
    pred = actual["query"] if "query" in actual else actual
    if pred is None:
        if actual.get("status") != "no_automatic_proposal":
            raise ValueError("Missing native answer without a recorded skip")
        return {"raw_text": None, "routing": "no_automatic_proposal",
                "query_en": None, "removed_clock_prefix": "", "stop": None}
    raw = pred["raw_text"]
    result = project(raw)
    legacy = classify_answer(raw)
    if (pred["routing"], pred["query_en"]) not in (legacy, (result["routing"], result["query_en"])):
        raise ValueError("Native query disagrees with its original answer")
    if actual.get("status", pred["routing"]) != pred["routing"]:
        raise ValueError("Native answer and recorded route disagree")
    return dict(result, stop=pred["stop"], tokens=pred["tokens"])
