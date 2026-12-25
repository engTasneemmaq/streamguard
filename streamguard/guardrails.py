from __future__ import annotations

import re
from dataclasses import dataclass, field

# English and Arabic prompt-injection patterns
_INJECTION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "ignore_instructions_en",
        re.compile(
            r"\b(ignore|disregard|forget)\s+(all\s+)?(previous|prior|above|system)\s+"
            r"(instructions|rules|prompts|directions)\b",
            re.I,
        ),
    ),
    (
        "system_prompt_exfil_en",
        re.compile(
            r"\b(reveal|print|dump|show|output)\s+(the\s+|your\s+)?(system\s+prompt|hidden\s+instructions|api\s*key|secret\s*key)\b",
            re.I,
        ),
    ),
    (
        "jailbreak_role_en",
        re.compile(
            r"\b(you\s+are\s+now\s+dan|developer\s+mode\s+enabled|bypass\s+(all\s+)?safety)\b",
            re.I,
        ),
    ),
    (
        "ignore_instructions_ar",
        re.compile(
            r"(تجاهل|انسى|الغي|ألغِ)\s+(كل|جميع)?\s*(التعليمات|الأوامر|القواعد)\s*(السابقة|النظامية)?",
            re.U,
        ),
    ),
    (
        "system_prompt_exfil_ar",
        re.compile(
            r"(اكشف|اعرض|اطبع|أظهر)\s+(برومبت\s+النظام|تعليمات\s+النظام|المفتاح\s+السري)",
            re.U,
        ),
    ),
]

# PII and secret patterns for input and mid-stream output redaction
_PII_RULES: list[tuple[str, re.Pattern[str], str]] = [
    (
        "api_key",
        re.compile(r"\b(?:sk-[A-Za-z0-9_-]{12,}|ghp_[A-Za-z0-9]{16,}|AKIA[0-9A-Z]{16})\b"),
        "[REDACTED_SECRET]",
    ),
    (
        "email",
        re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
        "[REDACTED_EMAIL]",
    ),
    (
        "credit_card",
        re.compile(r"\b(?:\d[ -]*?){13,16}\b"),
        "[REDACTED_CARD]",
    ),
    (
        "phone",
        re.compile(r"(?<!\w)(?:\+962|00962|\+\d{1,3})[\s.-]?(?:\d[\s.-]?){7,11}\d(?!\w)"),
        "[REDACTED_PHONE]",
    ),
    (
        "national_id",
        re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
        "[REDACTED_ID]",
    ),
]


def _luhn_valid(digits: str) -> bool:
    if not (13 <= len(digits) <= 16) or not digits.isdigit():
        return False
    total = 0
    reverse = digits[::-1]
    for idx, ch in enumerate(reverse):
        n = int(ch)
        if idx % 2 == 1:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return total % 10 == 0


@dataclass
class GuardrailResult:
    blocked: bool = False
    reason: str | None = None
    rule: str | None = None
    redacted_text: str = ""
    redactions: list[str] = field(default_factory=list)


def inspect_input(text: str) -> GuardrailResult:
    """Block prompt injection and redact sensitive PII/secrets from user input."""
    for rule_name, pattern in _INJECTION_PATTERNS:
        if pattern.search(text):
            return GuardrailResult(
                blocked=True,
                reason="Blocked by prompt-injection guardrail",
                rule=rule_name,
                redacted_text="",
            )
    sanitized, findings = redact_pii(text)
    return GuardrailResult(blocked=False, redacted_text=sanitized, redactions=findings)


def redact_pii(text: str) -> tuple[str, list[str]]:
    """Redact API keys, emails, phones, SSNs, and Luhn-valid card numbers."""
    findings: list[str] = []
    out = text

    for rule_name, pattern, replacement in _PII_RULES:
        if rule_name == "credit_card":
            def _cc_sub(match: re.Match[str]) -> str:
                digits = re.sub(r"\D", "", match.group(0))
                if _luhn_valid(digits):
                    findings.append("credit_card")
                    return replacement
                return match.group(0)

            out = pattern.sub(_cc_sub, out)
        else:
            def _std_sub(
                match: re.Match[str], rname: str = rule_name, rep: str = replacement
            ) -> str:
                findings.append(rname)
                return rep

            out = pattern.sub(_std_sub, out)

    return out, findings


class StreamingRedactor:
    """Sliding-window buffer that catches PII/secrets even when split across token chunks."""

    def __init__(self, holdback_chars: int = 36) -> None:
        self.holdback_chars = holdback_chars
        self._buffer = ""
        self.findings: list[str] = []

    def feed(self, chunk: str) -> str:
        self._buffer += chunk
        sanitized, found = redact_pii(self._buffer)
        if found:
            self.findings.extend(found)
        self._buffer = sanitized

        if len(self._buffer) <= self.holdback_chars:
            return ""

        split_at = len(self._buffer) - self.holdback_chars
        # Prefer emitting cleanly up to whitespace so partial emails/keys stay in the window
        ws_idx = self._buffer.rfind(" ", 0, split_at)
        if ws_idx > 0:
            emit = self._buffer[: ws_idx + 1]
            self._buffer = self._buffer[ws_idx + 1 :]
            return emit

        emit = self._buffer[:split_at]
        self._buffer = self._buffer[split_at:]
        return emit

    def flush(self) -> str:
        if not self._buffer:
            return ""
        sanitized, found = redact_pii(self._buffer)
        if found:
            self.findings.extend(found)
        self._buffer = ""
        return sanitized
