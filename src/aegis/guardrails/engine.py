"""Applies the guardrail policy to requests and responses.

Input side (in order): blocked terms, prompt size (``max_input_tokens``), prompt-injection score, PII. PII
handling modes: ``log`` (count only), ``redact`` (irreversible ``[REDACTED:EMAIL]``), ``pseudonymize``
(placeholders, restored in the response) and ``block``. Output side: placeholder restoration and optional
redaction of PII/secrets the model produced, for complete and streamed responses alike.
"""

from __future__ import annotations

import copy
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from aegis.config import GuardrailsConfig
from aegis.core.tokens import estimate_prompt_tokens
from aegis.errors import GuardrailError
from aegis.guardrails.injection import InjectionVerdict, score_text
from aegis.guardrails.pii import Pseudonymizer, StreamRestorer, redact, scan


@dataclass
class GuardReport:
    body: dict[str, Any]
    pseudonymizer: Pseudonymizer | None = None
    pii_counts: dict[str, int] = field(default_factory=dict)
    injection: InjectionVerdict = field(default_factory=InjectionVerdict)
    flagged: bool = False
    prompt_tokens: int = 0

    @property
    def needs_output_processing(self) -> bool:
        return self.pseudonymizer is not None and bool(self.pseudonymizer.backward)


def _map_text(body: dict[str, Any], fn: Callable[[str, str], str], roles: set[str] | None = None) -> None:
    """Apply ``fn(text, role)`` to every text span of every message (in place)."""
    for message in body.get("messages") or []:
        role = str(message.get("role", ""))
        if roles is not None and role not in roles:
            continue
        content = message.get("content")
        if isinstance(content, str):
            message["content"] = fn(content, role)
        elif isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and isinstance(part.get("text"), str):
                    part["text"] = fn(part["text"], role)
        for call in message.get("tool_calls") or []:
            func = call.get("function") or {}
            if isinstance(func.get("arguments"), str):
                func["arguments"] = fn(func["arguments"], role)


class GuardrailEngine:
    def __init__(self, config: GuardrailsConfig) -> None:
        self.config = config
        terms = [t for t in config.blocked_terms if t]
        self._blocked = re.compile("|".join(re.escape(t) for t in terms), re.IGNORECASE) if terms else None

    def inspect_request(self, body: dict[str, Any]) -> GuardReport:
        cfg = self.config
        report = GuardReport(body=body, prompt_tokens=estimate_prompt_tokens(body))

        if self._blocked is not None:
            pattern = self._blocked
            found = False

            def check(text: str, _role: str) -> str:
                nonlocal found
                found = found or pattern.search(text) is not None
                return text

            _map_text(body, check)
            if found:
                raise GuardrailError("the request contains a blocked term", code="blocked_term")

        if cfg.max_input_tokens and report.prompt_tokens > cfg.max_input_tokens:
            raise GuardrailError(
                f"the prompt is about {report.prompt_tokens} tokens; the limit is {cfg.max_input_tokens}",
                code="prompt_too_large",
            )

        inj = cfg.injection
        if inj.mode != "off":
            verdict = InjectionVerdict()

            def collect(text: str, _role: str) -> str:
                nonlocal verdict
                verdict = verdict.merge(score_text(text))
                return text

            _map_text(body, collect, set(inj.roles))
            report.injection = verdict
            if verdict.score >= inj.threshold:
                if inj.mode == "block":
                    raise GuardrailError(
                        f"possible prompt injection ({', '.join(verdict.reasons)})",
                        code="prompt_injection_detected",
                    )
                report.flagged = True

        pii = cfg.pii
        if pii.mode != "off":
            counts: dict[str, int] = {}
            entities: list[str] | None = list(pii.entities) if pii.entities is not None else None
            if pii.mode == "pseudonymize":
                pseudonymizer = Pseudonymizer(entities)
                body = report.body = copy.deepcopy(body)

                def pseudo(text: str, _role: str) -> str:
                    new, findings = pseudonymizer.apply(text)
                    for f in findings:
                        counts[f.entity] = counts.get(f.entity, 0) + 1
                    return new

                _map_text(body, pseudo)
                report.pseudonymizer = pseudonymizer
            else:

                def detect(text: str, _role: str) -> str:
                    findings = scan(text, entities)
                    for f in findings:
                        counts[f.entity] = counts.get(f.entity, 0) + 1
                    return redact(text, findings) if (findings and pii.mode == "redact") else text

                if pii.mode == "redact":
                    body = report.body = copy.deepcopy(body)
                _map_text(body, detect)
                if counts and pii.mode == "block":
                    raise GuardrailError(
                        f"the request contains sensitive data: {', '.join(sorted(counts))}",
                        code="pii_detected",
                    )
            report.pii_counts = counts
        return report

    # ------------------------------------------------------------------------------------------ output
    @property
    def redact_output(self) -> bool:
        return self.config.pii.mode in {"redact", "pseudonymize", "block"} and self.config.pii.scan_output

    def _output_entities(self) -> list[str] | None:
        return list(self.config.pii.entities) if self.config.pii.entities is not None else None

    def process_response(self, body: dict[str, Any], report: GuardReport) -> dict[str, Any]:
        if not (report.needs_output_processing or self.redact_output):
            return body
        entities = self._output_entities()

        def fix(text: str) -> str:
            if report.pseudonymizer is not None:
                text = report.pseudonymizer.restore(text)
            if self.redact_output:
                findings = scan(text, entities)
                if report.pseudonymizer is not None:  # don't redact what the client itself sent
                    findings = [f for f in findings if f.value not in report.pseudonymizer.forward]
                text = redact(text, findings) if findings else text
            return text

        for choice in body.get("choices") or []:
            message = choice.get("message") or {}
            if isinstance(message.get("content"), str):
                message["content"] = fix(message["content"])
            for call in message.get("tool_calls") or []:
                func = call.get("function") or {}
                if isinstance(func.get("arguments"), str):
                    func["arguments"] = fix(func["arguments"])
        return body

    def stream_restorer(self, report: GuardReport) -> StreamRestorer | None:
        if not (report.needs_output_processing or self.redact_output):
            return None
        return StreamRestorer(report.pseudonymizer, self._output_entities(), self.redact_output)
