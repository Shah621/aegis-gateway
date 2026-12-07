"""PII and secret detection with validators, redaction and reversible pseudonymisation.

Detection is pattern + checksum based (no model, microseconds per request): Luhn and issuer prefixes for card
numbers, ISO 13616 mod-97 for IBANs, area/group/serial rules for US SSNs, ``ipaddress`` for IPs, and
well-known token formats for credentials (cloud keys, API keys, JWTs, PEM private keys). Overlapping
matches are resolved by priority, then length.

Pseudonymisation replaces each distinct value with a stable placeholder (``<<EMAIL_1>>``) before the prompt
leaves the gateway and restores the original values in the response - including streamed responses, where a
placeholder can be split across chunks (``StreamRestorer`` holds back just enough text).
"""

from __future__ import annotations

import ipaddress
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field


def _luhn(digits: str) -> bool:
    total, parity = 0, len(digits) % 2
    for i, ch in enumerate(digits):
        d = int(ch)
        if i % 2 == parity:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


_CARD_PREFIX = re.compile(
    r"^(?:4|5[1-5]|2(?:2[2-9]|[3-6]\d|7[01]|720)|3[47]|6(?:011|5|4[4-9]|2)|35(?:2[89]|[3-8]\d)|3(?:0[0-5]|[68]))"
)


def _valid_card(value: str) -> bool:
    digits = re.sub(r"\D", "", value)
    return 13 <= len(digits) <= 19 and bool(_CARD_PREFIX.match(digits)) and _luhn(digits)


def _valid_iban(value: str) -> bool:
    iban = value.replace(" ", "").upper()
    if not 15 <= len(iban) <= 34:
        return False
    rearranged = iban[4:] + iban[:4]
    numeric = "".join(str(int(ch, 36)) for ch in rearranged)
    return int(numeric) % 97 == 1


def _valid_phone(value: str) -> bool:
    digits = re.sub(r"\D", "", value)
    return 10 <= len(digits) <= 15


def _valid_ip(value: str) -> bool:
    try:
        ip = ipaddress.ip_address(value)
    except ValueError:
        return False
    return not (ip.is_loopback or ip.is_unspecified)


@dataclass(frozen=True)
class Detector:
    entity: str
    pattern: re.Pattern[str]
    priority: int
    validate: Callable[[str], bool] | None = None


DETECTORS: tuple[Detector, ...] = (
    Detector(
        "private_key",
        re.compile(r"-----BEGIN (?:[A-Z]+ )?PRIVATE KEY-----[\s\S]+?-----END (?:[A-Z]+ )?PRIVATE KEY-----"),
        100,
    ),
    Detector("jwt", re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}"), 90),
    Detector(
        "api_key",
        re.compile(
            r"(?<![A-Za-z0-9_-])(?:sk-ant-[A-Za-z0-9_-]{20,}|sk-(?:proj-)?[A-Za-z0-9_-]{20,}|gh[pousr]_[A-Za-z0-9]{36,}"
            r"|xox[abprs]-[A-Za-z0-9-]{10,}|AIza[0-9A-Za-z_-]{35}|(?:sk|rk)_(?:live|test)_[0-9A-Za-z]{20,}"
            r"|ag-(?:live|test|dev)-[0-9A-Za-z]{20,})"
        ),
        85,
    ),
    Detector("aws_access_key", re.compile(r"\b(?:AKIA|ASIA|AIDA|AROA)[0-9A-Z]{16}\b"), 80),
    Detector("credit_card", re.compile(r"(?<![\d-])\d(?:[ -]?\d){12,18}(?![\d-])"), 70, _valid_card),
    Detector(
        "iban", re.compile(r"\b[A-Z]{2}\d{2}(?: ?[A-Z0-9]{4}){2,7}(?: ?[A-Z0-9]{1,4})?\b"), 65, _valid_iban
    ),
    Detector(
        "email",
        re.compile(r"(?<![\w.+-])[A-Za-z0-9._%+-]{1,64}@(?:[A-Za-z0-9-]{1,63}\.)+[A-Za-z]{2,24}(?![\w-])"),
        60,
    ),
    Detector(
        "us_ssn", re.compile(r"(?<![\d-])(?!000|666|9\d\d)\d{3}[- ](?!00)\d{2}[- ](?!0000)\d{4}(?![\d-])"), 55
    ),
    Detector(
        "phone",
        # not part of a longer run of digit groups (card numbers, account numbers)
        re.compile(
            r"(?<![\w+])(?<!\d[\s.-])(?:\+\d{1,3}[\s.-]?)?(?:\(\d{2,4}\)[\s.-]?|\d{2,4}[\s.-])\d{3,4}[\s.-]?\d{3,4}(?!\w)(?![\s.-]\d)"
        ),
        40,
        _valid_phone,
    ),
    Detector(
        "ip_address",
        re.compile(
            r"(?<![\w.:])(?:(?:\d{1,3}\.){3}\d{1,3}|(?:[0-9A-Fa-f]{1,4}:){7}[0-9A-Fa-f]{1,4}|(?:[0-9A-Fa-f]{1,4}:){1,6}:[0-9A-Fa-f]{1,4})(?![\w.:])"
        ),
        30,
        _valid_ip,
    ),
)


@dataclass(frozen=True)
class Finding:
    entity: str
    start: int
    end: int
    value: str


def scan(text: str, entities: Iterable[str] | None = None) -> list[Finding]:
    wanted = set(entities) if entities is not None else None
    candidates: list[tuple[int, int, int, str]] = []
    for det in DETECTORS:
        if wanted is not None and det.entity not in wanted:
            continue
        for m in det.pattern.finditer(text):
            if det.validate is None or det.validate(m.group(0)):
                candidates.append((m.start(), m.end(), det.priority, det.entity))
    # keep the strongest non-overlapping matches: priority first, then the longer span
    candidates.sort(key=lambda c: (-c[2], -(c[1] - c[0]), c[0]))
    taken: list[tuple[int, int, str]] = []
    for start, end, _, entity in candidates:
        if all(end <= s or start >= e for s, e, _ in taken):
            taken.append((start, end, entity))
    taken.sort()
    return [Finding(entity, s, e, text[s:e]) for s, e, entity in taken]


def redact(text: str, findings: list[Finding]) -> str:
    out, last = [], 0
    for f in findings:
        out.append(text[last : f.start])
        out.append(f"[REDACTED:{f.entity.upper()}]")
        last = f.end
    out.append(text[last:])
    return "".join(out)


_PLACEHOLDER = re.compile(r"<<([A-Z_]+)_(\d+)>>")


@dataclass
class Pseudonymizer:
    """Per-request mapping between sensitive values and placeholders."""

    entities: list[str] | None = None
    forward: dict[str, str] = field(default_factory=dict)
    backward: dict[str, str] = field(default_factory=dict)
    counts: dict[str, int] = field(default_factory=dict)

    def apply(self, text: str) -> tuple[str, list[Finding]]:
        findings = scan(text, self.entities)
        if not findings:
            return text, findings
        out, last = [], 0
        for f in findings:
            placeholder = self.forward.get(f.value)
            if placeholder is None:
                n = self.counts[f.entity] = self.counts.get(f.entity, 0) + 1
                placeholder = f"<<{f.entity.upper()}_{n}>>"
                self.forward[f.value], self.backward[placeholder] = placeholder, f.value
            out += [text[last : f.start], placeholder]
            last = f.end
        out.append(text[last:])
        return "".join(out), findings

    def restore(self, text: str) -> str:
        if not self.backward or "<<" not in text:
            return text
        return _PLACEHOLDER.sub(lambda m: self.backward.get(m.group(0), m.group(0)), text)


class StreamRestorer:
    """Restores placeholders (and optionally redacts PII) in streamed text, holding back only text that might
    still be completed by the next chunk: an unfinished ``<<...`` placeholder, or the last ``holdback``
    characters when output redaction is on (a phone number or email can span chunks)."""

    def __init__(
        self,
        pseudonymizer: Pseudonymizer | None,
        redact_entities: list[str] | None,
        redact_output: bool,
        holdback: int = 96,
    ) -> None:
        self.pseudonymizer = pseudonymizer
        self.redact_output = redact_output
        self.entities = redact_entities
        self.holdback = holdback
        self.buffer = ""

    def _render(self, text: str) -> str:
        if self.pseudonymizer is not None:
            text = self.pseudonymizer.restore(text)
        if self.redact_output:
            findings = scan(text, self.entities)
            if self.pseudonymizer is not None:  # values the client itself sent are restored, not redacted
                findings = [f for f in findings if f.value not in self.pseudonymizer.forward]
            text = redact(text, findings)
        return text

    def feed(self, delta: str) -> str:
        self.buffer += delta
        safe = len(self.buffer)
        if self.pseudonymizer is not None and self.pseudonymizer.backward:
            open_at = self.buffer.rfind("<<")
            if open_at != -1 and ">>" not in self.buffer[open_at:] and safe - open_at <= 64:
                safe = open_at
            elif self.buffer.endswith("<"):
                safe -= 1
        if self.redact_output:
            safe = min(safe, max(len(self.buffer) - self.holdback, 0))
            for f in scan(self.buffer, self.entities):  # never cut through a match
                if f.start < safe < f.end:
                    safe = f.start
        if safe <= 0:
            return ""
        out, self.buffer = self.buffer[:safe], self.buffer[safe:]
        return self._render(out)

    def flush(self) -> str:
        out, self.buffer = self.buffer, ""
        return self._render(out) if out else ""
