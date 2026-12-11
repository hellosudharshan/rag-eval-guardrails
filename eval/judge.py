"""LLM-as-judge prompts for faithfulness and answer relevance (run with the local model).

These scores come from a small judge model, so treat them as rough signals, not ground truth.
"""

from __future__ import annotations

import json
import re

from rag.llm import JUDGE_MARKER

FAITHFULNESS_SYSTEM = f"""{JUDGE_MARKER}. You check whether an answer is supported by a context.
Split the ANSWER into its factual claims (ignore citation markers like [1]).
Count how many claims are directly supported by the CONTEXT.
Reply with JSON only: {{"claims": <number of claims>, "supported": <number supported>}}"""

RELEVANCE_SYSTEM = f"""{JUDGE_MARKER}. Rate how well the ANSWER answers the QUESTION, using the
REFERENCE answer as the expected content.
5 = fully answers and agrees with the reference; 3 = partly answers; 1 = does not answer or contradicts it.
Reply with JSON only: {{"score": <1-5>}}"""


def _json(text: str) -> dict:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.S)
        if match:
            try:
                return json.loads(match.group(0))
            except json.JSONDecodeError:
                pass
    return {}


def faithfulness(llm, context: str, answer: str) -> float | None:
    out = llm.generate(FAITHFULNESS_SYSTEM, f"CONTEXT:\n{context}\n\nANSWER:\n{answer}", json_mode=True)
    data = _json(out.text)
    try:
        claims, supported = int(data["claims"]), int(data["supported"])
    except (KeyError, TypeError, ValueError):
        return None
    if claims <= 0:
        return None
    return max(0.0, min(1.0, supported / claims))


def relevance(llm, question: str, reference: str, answer: str) -> float | None:
    prompt = f"QUESTION:\n{question}\n\nREFERENCE:\n{reference}\n\nANSWER:\n{answer}"
    data = _json(llm.generate(RELEVANCE_SYSTEM, prompt, json_mode=True).text)
    try:
        score = float(data["score"])
    except (KeyError, TypeError, ValueError):
        return None
    return (max(1.0, min(5.0, score)) - 1) / 4
