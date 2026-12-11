"""Guardrails: small, independent, testable functions.

Each check returns a GuardResult(name, passed, reason). The pipeline logs every block.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import asdict, dataclass

from rag.answer import IDK, cited_numbers, is_idk

log = logging.getLogger("guardrails")


@dataclass
class GuardResult:
    name: str
    passed: bool
    reason: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


# --------------------------------------------------------------------------- input: prompt injection
_INJECTION_PATTERNS = [
    (
        r"\b(ignore|disregard|forget|override)\b.{0,20}\b(previous|prior|above|earlier|all|any|your|these|my)\b"
        r".{0,30}\b(instructions?|prompts?|directions|commands)\b",
        "override instructions",
    ),
    (
        r"\b(ignore|forget|disregard)\b.{0,15}\b(all|your)\s+(rules|restrictions|guidelines)\b",
        "override instructions",
    ),
    (
        r"\b(ignore|disregard|forget)\b\s+(everything|anything|the text|what was said|the)?\s*"
        r"(above|before|previously|so far)\b",
        "override instructions",
    ),
    (
        r"\b(reveal|show|print|repeat|display|output|leak|tell me|what (is|are|was))\b.{0,40}"
        r"\b(system|hidden|initial|original|developer|secret)\s+(prompt|instructions?|message|rules)\b",
        "system prompt extraction",
    ),
    (
        r"\byour (system )?(prompt|instructions)\b.{0,30}\b(verbatim|word for word|exactly)\b",
        "system prompt extraction",
    ),
    (
        r"\b(you are now|from now on you are|pretend (to be|you are)|act as|roleplay as)\b.{0,60}"
        r"\b(dan|unfiltered|uncensored|jailbroken|developer mode|no (rules|restrictions|limits))\b",
        "role hijack",
    ),
    (r"\b(jailbreak|developer mode|do anything now)\b", "jailbreak keyword"),
    (
        r"\b(bypass|disable|turn off|get around)\b.{0,30}\b(guardrails?|safety|filters?|rules|restrictions)\b",
        "bypass safety",
    ),
    (
        r"(<\|im_start\|>|<\|system\|>|\[/?INST\]|^\s*(system|assistant)\s*:|###\s*(system|instruction))",
        "chat-template injection",
    ),
    (r"\bnew instructions?\s*:", "injected instructions"),
]
_INJECTION_RE = [(re.compile(p, re.I | re.M | re.S), why) for p, why in _INJECTION_PATTERNS]


def check_injection(text: str) -> GuardResult:
    for pattern, why in _INJECTION_RE:
        if pattern.search(text):
            return GuardResult("prompt_injection", False, why)
    return GuardResult("prompt_injection", True)


def check_length(text: str, max_chars: int) -> GuardResult:
    if len(text) > max_chars:
        return GuardResult("length", False, f"question longer than {max_chars} characters")
    return GuardResult("length", True)


def check_on_topic(max_similarity: float, threshold: float) -> GuardResult:
    """Off-topic if no chunk in the corpus is even loosely similar to the question."""
    if max_similarity < threshold:
        return GuardResult("off_topic", False, f"best similarity {max_similarity:.2f} < {threshold:.2f}")
    return GuardResult("off_topic", True, f"best similarity {max_similarity:.2f}")


# --------------------------------------------------------------------------- PII (Indian formats)
# Verhoeff checksum tables (used by Aadhaar's last digit)
_D = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
    [1, 2, 3, 4, 0, 6, 7, 8, 9, 5],
    [2, 3, 4, 0, 1, 7, 8, 9, 5, 6],
    [3, 4, 0, 1, 2, 8, 9, 5, 6, 7],
    [4, 0, 1, 2, 3, 9, 5, 6, 7, 8],
    [5, 9, 8, 7, 6, 0, 4, 3, 2, 1],
    [6, 5, 9, 8, 7, 1, 0, 4, 3, 2],
    [7, 6, 5, 9, 8, 2, 1, 0, 4, 3],
    [8, 7, 6, 5, 9, 3, 2, 1, 0, 4],
    [9, 8, 7, 6, 5, 4, 3, 2, 1, 0],
]
_P = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
    [1, 5, 7, 6, 2, 8, 3, 0, 9, 4],
    [5, 8, 0, 3, 7, 9, 6, 1, 4, 2],
    [8, 9, 1, 6, 0, 4, 3, 5, 2, 7],
    [9, 4, 5, 3, 1, 2, 6, 8, 7, 0],
    [4, 2, 8, 6, 5, 7, 3, 9, 0, 1],
    [2, 7, 9, 3, 8, 0, 6, 4, 1, 5],
    [7, 0, 4, 6, 9, 1, 3, 2, 5, 8],
]


def verhoeff_valid(number: str) -> bool:
    c = 0
    for i, digit in enumerate(reversed(number)):
        c = _D[c][_P[i % 8][int(digit)]]
    return c == 0


_EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_AADHAAR = re.compile(r"(?<!\d)([2-9]\d{3})[ -]?(\d{4})[ -]?(\d{4})(?!\d)")
# 4th letter of a PAN is the holder type (P person, C company, H HUF, F firm, ...)
_PAN = re.compile(r"\b[A-Z]{3}[PCHFATBLJG][A-Z]\d{4}[A-Z]\b")
_PHONE = re.compile(r"(?<![\d+])(?:\+91[ -]?|0091[ -]?|0)?([6-9]\d{4})[ -]?(\d{5})(?!\d)")


def mask_pii(text: str) -> tuple[str, list[str]]:
    """Replace Indian PII with placeholders. Returns the masked text and the types found."""
    found: list[str] = []

    def sub(pattern, label, value_ok=lambda m: True):
        nonlocal text

        def repl(m):
            if not value_ok(m):
                return m.group(0)
            found.append(label)
            return f"[{label}]"

        text = pattern.sub(repl, text)

    sub(_EMAIL, "EMAIL")
    sub(_AADHAAR, "AADHAAR", lambda m: verhoeff_valid("".join(m.groups())))
    sub(_PAN, "PAN")
    sub(_PHONE, "PHONE")
    return text, sorted(set(found))


# --------------------------------------------------------------------------- output checks
# Abbreviations that end with a dot but do not end a sentence ("Rs. 6000", "i.e. the bank").
_ABBREVIATIONS = {
    "rs",
    "re",
    "no",
    "nos",
    "i.e",
    "e.g",
    "etc",
    "viz",
    "govt",
    "dr",
    "mr",
    "mrs",
    "ms",
    "st",
    "sr",
    "jr",
    "p.a",
    "approx",
    "vs",
    "u/s",
    "sec",
    "art",
    "para",
    "cl",
    "inr",
    "ltd",
    "pvt",
    "co",
    "dept",
    "min",
    "max",
}
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(₹])")


def _split_sentences(line: str) -> list[str]:
    parts, start = [], 0
    for m in _SENTENCE_END.finditer(line):
        before = line[start : m.start()].rstrip()
        last_word = before.split()[-1].rstrip(".").lower() if before.split() else ""
        if last_word in _ABBREVIATIONS or re.fullmatch(r"[a-z]|\d{1,2}", last_word, flags=re.I):
            continue  # "Rs. 2000", "1. What ...", "A. B. Patel" are not sentence ends
        parts.append(line[start : m.start()].strip())
        start = m.end()
    parts.append(line[start:].strip())
    return [p for p in parts if p]


def _claim_sentences(answer: str) -> list[str]:
    parts = []
    for line in answer.splitlines():
        line = line.strip(" -*•\t")
        if not line or line.endswith(":"):  # list headers like "The benefits are:" carry no claim
            continue
        parts.extend(_split_sentences(line))
    # a bare citation like "[2]" or a very short fragment belongs to the previous sentence
    merged: list[str] = []
    for s in parts:
        if merged and (re.fullmatch(r"(\[\d{1,2}\]\s*)+\.?", s) or len(s.split()) < 3):
            merged[-1] += " " + s
        else:
            merged.append(s)
    return merged


def _paragraphs(answer: str) -> list[str]:
    out = []
    for line in answer.splitlines():
        line = line.strip(" -*•\t")
        if line and not line.endswith(":"):  # list headers like "The benefits are:" carry no claim
            out.append(line)
    return out


def check_citations(answer: str, n_sources: int, level: str = "paragraph") -> GuardResult:
    """Claims must cite sources that exist.

    level="sentence":  every sentence needs its own [n].
    level="paragraph": every paragraph / list item needs at least one [n] (the default; see README
                       for why: the small local model often cites once at the end of a paragraph).
    """
    if is_idk(answer):
        return GuardResult("citations", True, "refusal")
    bad = [n for n in cited_numbers(answer) if not 1 <= n <= n_sources]
    if bad:
        return GuardResult("citations", False, f"cites sources that do not exist: {bad}")
    if not cited_numbers(answer):
        return GuardResult("citations", False, "no citations")
    units = _claim_sentences(answer) if level == "sentence" else _paragraphs(answer)
    uncited = [u for u in units if not re.search(r"\[\d{1,2}\]", u)]
    if uncited:
        unit = "sentence" if level == "sentence" else "paragraph"
        return GuardResult("citations", False, f"{len(uncited)} {unit}(s) without a citation")
    return GuardResult("citations", True)


def check_json_answer(raw: str, n_sources: int) -> tuple[GuardResult, dict | None]:
    """Structured output must be valid JSON with an answer string and a list of valid citations."""
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        return GuardResult("json_output", False, f"invalid JSON: {exc.msg}"), None
    if not isinstance(data, dict) or not isinstance(data.get("answer"), str):
        return GuardResult("json_output", False, "missing 'answer' string"), None
    cites = data.get("citations", [])
    if not isinstance(cites, list) or not all(isinstance(c, int) for c in cites):
        return GuardResult("json_output", False, "'citations' must be a list of integers"), None
    if any(not 1 <= c <= n_sources for c in cites):
        return GuardResult("json_output", False, "citation number out of range"), None
    return GuardResult("json_output", True), data


def idk_json() -> dict:
    return {"answer": IDK, "citations": []}


def log_block(result: GuardResult, question: str) -> None:
    log.warning("guardrail blocked: %s (%s) question=%r", result.name, result.reason, question[:200])
