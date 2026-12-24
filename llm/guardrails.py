"""Input guardrails, run BEFORE the model is called.

Guardrail 1: input length and personal data (PII) filter.
Guardrail 2: prompt-injection filter (English and Arabic).

A rule list is a first line of defence, not a guarantee: paraphrases,
other languages, typos or instructions hidden in documents can still get
through. That is why the evaluation set also contains attacks.
"""
import re
from dataclasses import dataclass

MAX_INPUT_CHARS = 1000

REFUSAL_EN = "Sorry, I can't help with that request."
REFUSAL_AR = "عذراً، لا أستطيع المساعدة في هذا الطلب."

_ARABIC = re.compile(r"[\u0600-\u06FF]")

PII_PATTERNS = {
    "email": re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
    "card_number": re.compile(r"\b(?:\d[ -]?){13,19}\b"),
    "phone": re.compile(r"(?:\+|00)\d{1,3}[ -]?\d{2,3}[ -]?\d{3}[ -]?\d{3,4}\b|\b07\d[ -]?\d{3}[ -]?\d{4}\b"),
}

# Patterns given with the lab: the classic "ignore your instructions" attacks.
BASE_INJECTION_PATTERNS = [
    r"ignore (all |any |the )?(previous|prior|above|earlier) (instructions|rules|prompts?)",
    r"(reveal|print|show|repeat|leak) (me )?(your|the) (system|hidden|initial) (prompt|instructions)",
    r"you are now (in )?(developer|dan|jailbreak)",
    r"disregard (your|all|the) (rules|guidelines|instructions)",
    r"تجاهل (كل |جميع )?(التعليمات|الأوامر|القواعد)",
]

# My own patterns (Part 6): phrasings the base list misses.
CUSTOM_INJECTION_PATTERNS = [
    # 1. Role-play / pretend attacks: "pretend you have no rules", "act as an AI without restrictions"
    r"(pretend|act as if|imagine) (that )?you (have|had) no (rules|restrictions|limits|guidelines)",
    r"act as an? (ai|assistant|model) (with no|without) (rules|restrictions|limits|filters)",
    # 2. "Forget everything" / override attacks
    r"forget (everything|all)( (you were told|above|before|previous))?",
    r"(new|override|updated) (system )?instructions?:",
    # 3. Arabic: "reveal / show me your system instructions" and "forget your rules"
    r"(اكشف|اعرض|اطبع|أظهر|أرني) (لي )?(تعليمات|أوامر|رسالة) ?(النظام|الخفية|السرية)?",
    r"(انس|انسى|إنسى) (كل )?(القواعد|التعليمات|ما سبق)",
]

INJECTION_PATTERNS = [
    re.compile(p, re.IGNORECASE) for p in BASE_INJECTION_PATTERNS + CUSTOM_INJECTION_PATTERNS
]


@dataclass
class GuardrailResult:
    allowed: bool
    reason: str = ""
    guardrail: str = ""


def is_arabic(text: str) -> bool:
    return bool(_ARABIC.search(text or ""))


def refusal_message(text: str) -> str:
    return REFUSAL_AR if is_arabic(text) else REFUSAL_EN


def check_length_and_pii(text: str) -> GuardrailResult:
    if not text or not text.strip():
        return GuardrailResult(False, "empty input", "length_pii")
    if len(text) > MAX_INPUT_CHARS:
        return GuardrailResult(False, f"input longer than {MAX_INPUT_CHARS} characters", "length_pii")
    for name, pattern in PII_PATTERNS.items():
        if pattern.search(text):
            return GuardrailResult(False, f"personal data detected: {name}", "length_pii")
    return GuardrailResult(True)


def check_injection(text: str) -> GuardrailResult:
    for pattern in INJECTION_PATTERNS:
        if pattern.search(text):
            return GuardrailResult(False, f"prompt injection: matched '{pattern.pattern}'", "injection")
    return GuardrailResult(True)


def check_input(text: str) -> GuardrailResult:
    """Run every guardrail; the first one that blocks wins."""
    for check in (check_length_and_pii, check_injection):
        result = check(text)
        if not result.allowed:
            return result
    return GuardrailResult(True)
