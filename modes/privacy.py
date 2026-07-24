from __future__ import annotations

import re
from dataclasses import dataclass

from modes.models import (
    OnlineAction,
    OnlineUseDecision,
    PrivacyContext,
    PrivacyDecision,
    PrivacyLevel,
)


@dataclass(frozen=True, slots=True)
class PrivacyPolicyConfig:
    allow_public_search: bool = True
    allow_public_sites: bool = True
    allow_remote_llm: bool = False
    allow_external_voice: bool = False
    require_confirmation_for_personal_data: bool = True
    require_confirmation_for_local_content: bool = True
    block_secrets_even_when_confirmed: bool = True


class PrivacyPolicy:
    """
    Decide se conteúdo pode sair do computador.

    Segredos ficam bloqueados. Dados pessoais, memória e conteúdo local
    exigem autorização explícita. Pesquisas públicas podem usar internet.
    """

    SECRET_PATTERNS = (
        (
            "private_key",
            re.compile(
                r"-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----",
                re.IGNORECASE,
            ),
        ),
        (
            "jwt",
            re.compile(
                r"\beyJ[A-Za-z0-9_-]{10,}\."
                r"[A-Za-z0-9_-]{10,}\."
                r"[A-Za-z0-9_-]{10,}\b"
            ),
        ),
        (
            "api_key_or_token",
            re.compile(
                r"(?i)\b(?:api[_ -]?key|access[_ -]?token|"
                r"auth[_ -]?token|secret[_ -]?key|password|senha)"
                r"\s*[:=]\s*[\"']?[A-Za-z0-9_\-./+=]{8,}"
            ),
        ),
        (
            "aws_access_key",
            re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
        ),
    )

    PERSONAL_PATTERNS = (
        (
            "email",
            re.compile(
                r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b",
                re.IGNORECASE,
            ),
        ),
        (
            "cpf",
            re.compile(r"\b\d{3}\.?\d{3}\.?\d{3}-?\d{2}\b"),
        ),
        (
            "windows_user_path",
            re.compile(
                r"(?i)\b[A-Z]:\\Users\\[^\\\s]+(?:\\[^\r\n]*)?"
            ),
        ),
        (
            "phone",
            re.compile(
                r"(?<!\d)(?:\+?55\s*)?"
                r"(?:\(?\d{2}\)?\s*)?"
                r"9?\d{4}[-\s]?\d{4}(?!\d)"
            ),
        ),
    )

    SENSITIVE_PATTERNS = (
        (
            "banking",
            re.compile(
                r"(?i)\b(?:conta bancária|conta bancaria|"
                r"agência bancária|agencia bancaria|"
                r"cartão de crédito|cartao de credito|"
                r"dados bancários|dados bancarios)\b"
            ),
        ),
        (
            "medical",
            re.compile(
                r"(?i)\b(?:prontuário|prontuario|diagnóstico|diagnostico|"
                r"exame médico|exame medico|receita médica|receita medica|"
                r"histórico médico|historico medico)\b"
            ),
        ),
    )

    def __init__(
        self,
        config: PrivacyPolicyConfig | None = None,
    ) -> None:
        self.config = config or PrivacyPolicyConfig()

    @staticmethod
    def _clean_text(text: str) -> str:
        return str(text or "").strip()

    @classmethod
    def _matches(
        cls,
        text: str,
        patterns: tuple[tuple[str, re.Pattern[str]], ...],
    ) -> tuple[str, ...]:
        found: list[str] = []

        for category, pattern in patterns:
            if pattern.search(text):
                found.append(category)

        return tuple(found)

    def classify(
        self,
        text: str,
        *,
        context: PrivacyContext | None = None,
    ) -> tuple[PrivacyLevel, tuple[str, ...]]:
        context = context or PrivacyContext()
        cleaned = self._clean_text(text)

        secret_categories = self._matches(
            cleaned,
            self.SECRET_PATTERNS,
        )
        if secret_categories:
            return PrivacyLevel.SECRET, secret_categories

        sensitive_categories = list(
            self._matches(
                cleaned,
                self.SENSITIVE_PATTERNS,
            )
        )

        if context.contains_file_content:
            sensitive_categories.append("local_file_content")

        if context.contains_memory:
            sensitive_categories.append("long_term_memory")

        if sensitive_categories:
            return (
                PrivacyLevel.SENSITIVE,
                tuple(dict.fromkeys(sensitive_categories)),
            )

        personal_categories = list(
            self._matches(
                cleaned,
                self.PERSONAL_PATTERNS,
            )
        )

        if context.contains_personal_data:
            personal_categories.append("personal_context")

        if personal_categories:
            return (
                PrivacyLevel.PERSONAL,
                tuple(dict.fromkeys(personal_categories)),
            )

        return PrivacyLevel.PUBLIC, ()

    def _action_allowed_by_configuration(
        self,
        action: OnlineAction,
    ) -> bool:
        if action == OnlineAction.PUBLIC_SEARCH:
            return self.config.allow_public_search

        if action == OnlineAction.OPEN_PUBLIC_SITE:
            return self.config.allow_public_sites

        if action == OnlineAction.REMOTE_LLM:
            return self.config.allow_remote_llm

        if action in {
            OnlineAction.EXTERNAL_TTS,
            OnlineAction.EXTERNAL_STT,
        }:
            return self.config.allow_external_voice

        return False

    def evaluate(
        self,
        text: str,
        *,
        action: OnlineAction,
        context: PrivacyContext | None = None,
    ) -> PrivacyDecision:
        context = context or PrivacyContext()
        level, categories = self.classify(
            text,
            context=context,
        )
        reasons: list[str] = []

        if not self._action_allowed_by_configuration(action):
            return PrivacyDecision(
                action=action,
                level=level,
                decision=OnlineUseDecision.LOCAL_ONLY,
                reasons=(
                    "O uso online desta categoria está desabilitado "
                    "pela política de privacidade.",
                ),
                detected_categories=categories,
            )

        if level == PrivacyLevel.SECRET:
            return PrivacyDecision(
                action=action,
                level=level,
                decision=OnlineUseDecision.BLOCK_ONLINE,
                reasons=(
                    "Foi detectado um possível segredo.",
                    "Segredos não podem ser enviados para serviços externos.",
                ),
                detected_categories=categories,
            )

        needs_confirmation = (
            (
                level == PrivacyLevel.PERSONAL
                and self.config.require_confirmation_for_personal_data
            )
            or (
                level == PrivacyLevel.SENSITIVE
                and self.config.require_confirmation_for_local_content
            )
        )

        if needs_confirmation and not context.user_confirmed_online:
            reasons.append(
                "O conteúdo possui dados pessoais, sensíveis, memória "
                "ou conteúdo de arquivo local."
            )
            reasons.append(
                "É necessária autorização explícita antes do uso online."
            )
            return PrivacyDecision(
                action=action,
                level=level,
                decision=OnlineUseDecision.REQUIRE_CONFIRMATION,
                reasons=tuple(reasons),
                detected_categories=categories,
            )

        if needs_confirmation and context.user_confirmed_online:
            reasons.append(
                "O usuário autorizou explicitamente esta operação online."
            )

        if level == PrivacyLevel.PUBLIC:
            reasons.append(
                "O pedido foi classificado como conteúdo público."
            )

        return PrivacyDecision(
            action=action,
            level=level,
            decision=OnlineUseDecision.ALLOW_ONLINE,
            reasons=tuple(reasons),
            detected_categories=categories,
            user_confirmation_used=(
                needs_confirmation
                and context.user_confirmed_online
            ),
        )
