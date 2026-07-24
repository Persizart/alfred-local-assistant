from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, replace
from typing import Pattern

from memory.models import (
    MemoryCandidate,
    MemorySensitivity,
    normalize_text,
)


@dataclass(frozen=True, slots=True)
class MemoryPolicyConfig:
    allow_automatic_personal: bool = False
    allow_explicit_sensitive: bool = False
    allow_secrets: bool = False
    maximum_value_characters: int = 2000
    minimum_automatic_confidence: float = 0.72
    minimum_automatic_importance: float = 0.35


@dataclass(frozen=True, slots=True)
class MemoryPolicyDecision:
    allowed: bool
    candidate: MemoryCandidate | None
    reason: str
    detected_sensitivity: MemorySensitivity


class MemoryPolicy:
    """Política local e conservadora para memória pessoal."""

    SECRET_PATTERNS: tuple[Pattern[str], ...] = (
        re.compile(
            r"\b(?:senha|password|passphrase|pin)\b\s*[:=]\s*\S+",
            re.IGNORECASE,
        ),
        re.compile(
            r"\b(?:api[_ -]?key|token|secret|chave privada)\b"
            r"\s*[:=]\s*\S+",
            re.IGNORECASE,
        ),
        re.compile(r"\bsk-[A-Za-z0-9_-]{16,}\b"),
        re.compile(
            r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"
        ),
    )

    SENSITIVE_PATTERNS: tuple[Pattern[str], ...] = (
        re.compile(r"\b\d{3}\.?\d{3}\.?\d{3}-?\d{2}\b"),
        re.compile(
            r"\b(?:cpf|rg|passaporte|passport)\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\b(?:cart[aã]o|credit card)\b.*"
            r"\b\d{4}(?:[ -]?\d{4}){3}\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\b(?:diagn[oó]stico|doen[cç]a|medica[cç][aã]o|"
            r"terapia)\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\b(?:conta banc[aá]ria|ag[eê]ncia|pix|sal[aá]rio|"
            r"renda)\b",
            re.IGNORECASE,
        ),
    )

    PERSONAL_PATTERNS: tuple[Pattern[str], ...] = (
        re.compile(
            r"\b(?:endere[cç]o|telefone|celular|e-?mail|"
            r"anivers[aá]rio)\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\b(?:fam[ií]lia|esposa|marido|filho|filha|"
            r"namorada|namorado)\b",
            re.IGNORECASE,
        ),
    )

    _SENSITIVITY_ORDER = {
        MemorySensitivity.NORMAL: 0,
        MemorySensitivity.PERSONAL: 1,
        MemorySensitivity.SENSITIVE: 2,
        MemorySensitivity.SECRET: 3,
    }

    def __init__(
        self,
        config: MemoryPolicyConfig | None = None,
    ) -> None:
        self.config = config or MemoryPolicyConfig()

    @staticmethod
    def fingerprint(candidate: MemoryCandidate) -> str:
        payload = "|".join(
            (
                normalize_text(candidate.subject),
                candidate.kind.value,
                candidate.normalized_key,
                normalize_text(candidate.value),
            )
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def detect_sensitivity(self, text: str) -> MemorySensitivity:
        if any(pattern.search(text) for pattern in self.SECRET_PATTERNS):
            return MemorySensitivity.SECRET
        if any(
            pattern.search(text)
            for pattern in self.SENSITIVE_PATTERNS
        ):
            return MemorySensitivity.SENSITIVE
        if any(
            pattern.search(text)
            for pattern in self.PERSONAL_PATTERNS
        ):
            return MemorySensitivity.PERSONAL
        return MemorySensitivity.NORMAL

    def evaluate(
        self,
        candidate: MemoryCandidate,
        *,
        automatic: bool,
    ) -> MemoryPolicyDecision:
        if len(candidate.value) > self.config.maximum_value_characters:
            return MemoryPolicyDecision(
                allowed=False,
                candidate=None,
                reason="A memória ultrapassa o limite de tamanho.",
                detected_sensitivity=candidate.sensitivity,
            )

        detected = self.detect_sensitivity(
            f"{candidate.key} {candidate.value}"
        )
        sensitivity = max(
            candidate.sensitivity,
            detected,
            key=self._SENSITIVITY_ORDER.__getitem__,
        )
        candidate = replace(candidate, sensitivity=sensitivity)

        if (
            sensitivity is MemorySensitivity.SECRET
            and not self.config.allow_secrets
        ):
            return MemoryPolicyDecision(
                allowed=False,
                candidate=None,
                reason=(
                    "Segredos, senhas, tokens e chaves privadas não "
                    "são armazenados na memória."
                ),
                detected_sensitivity=sensitivity,
            )

        if automatic:
            if (
                sensitivity is MemorySensitivity.PERSONAL
                and not candidate.explicit
                and not self.config.allow_automatic_personal
            ):
                return MemoryPolicyDecision(
                    allowed=False,
                    candidate=None,
                    reason=(
                        "Dado pessoal exige pedido explícito para ser "
                        "memorizado."
                    ),
                    detected_sensitivity=sensitivity,
                )

            if sensitivity in {
                MemorySensitivity.SENSITIVE,
                MemorySensitivity.SECRET,
            }:
                return MemoryPolicyDecision(
                    allowed=False,
                    candidate=None,
                    reason=(
                        "Informação sensível não é armazenada "
                        "automaticamente."
                    ),
                    detected_sensitivity=sensitivity,
                )

            if (
                candidate.confidence
                < self.config.minimum_automatic_confidence
            ):
                return MemoryPolicyDecision(
                    allowed=False,
                    candidate=None,
                    reason=(
                        "Confiança insuficiente para memória "
                        "automática."
                    ),
                    detected_sensitivity=sensitivity,
                )

            if (
                candidate.importance
                < self.config.minimum_automatic_importance
            ):
                return MemoryPolicyDecision(
                    allowed=False,
                    candidate=None,
                    reason=(
                        "Importância insuficiente para memória "
                        "automática."
                    ),
                    detected_sensitivity=sensitivity,
                )

        if (
            sensitivity is MemorySensitivity.SENSITIVE
            and not (
                candidate.explicit
                and self.config.allow_explicit_sensitive
            )
        ):
            return MemoryPolicyDecision(
                allowed=False,
                candidate=None,
                reason=(
                    "Informação sensível só pode ser armazenada com "
                    "permissão explícita habilitada."
                ),
                detected_sensitivity=sensitivity,
            )

        return MemoryPolicyDecision(
            allowed=True,
            candidate=candidate,
            reason="Memória permitida pela política.",
            detected_sensitivity=sensitivity,
        )
