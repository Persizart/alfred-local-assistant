from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from typing import Any, Mapping, Protocol, Sequence

from memory.models import (
    MemoryCandidate,
    MemoryExtractionResult,
    MemoryKind,
    MemorySensitivity,
    normalize_text,
)


class ChatProvider(Protocol):
    def chat(self, messages: list[dict[str, str]]) -> str:
        ...


@dataclass(frozen=True, slots=True)
class MemoryExtractorConfig:
    use_llm: bool = False
    maximum_candidates: int = 8
    minimum_text_characters: int = 4


class MemoryExtractor:
    """Extrator conservador de fatos explícitos do usuário."""

    _QUESTION_PREFIXES = (
        "qual ",
        "quem ",
        "como ",
        "onde ",
        "quando ",
        "por que ",
        "porque ",
        "o que ",
        "que ",
        "voce sabe ",
        "você sabe ",
        "lembra ",
        "lembre ",
    )

    PATTERNS: tuple[
        tuple[re.Pattern[str], str, MemoryKind, float, float],
        ...,
    ] = (
        (
            re.compile(
                r"\b(?:meu nome [ée]|pode me chamar de|me chamo)\s+"
                r"(?P<value>[A-Za-zÀ-ÖØ-öø-ÿ' -]{2,80}?)"
                r"(?=\s+(?:e|mas|porque|porém|porem)\b|[.!?,;\n]|$)",
                re.IGNORECASE,
            ),
            "nome",
            MemoryKind.IDENTITY,
            0.95,
            0.98,
        ),
        (
            re.compile(
                r"\b(?:eu prefiro|prefiro)\s+"
                r"(?P<value>[^.!?\n]{3,240})",
                re.IGNORECASE,
            ),
            "preferência",
            MemoryKind.PREFERENCE,
            0.78,
            0.92,
        ),
        (
            re.compile(
                r"\b(?:eu n[aã]o gosto de|n[aã]o gosto de)\s+"
                r"(?P<value>[^.!?\n]{3,240})",
                re.IGNORECASE,
            ),
            "aversão",
            MemoryKind.PREFERENCE,
            0.72,
            0.90,
        ),
        (
            re.compile(
                r"\b(?:eu gosto de|gosto de)\s+"
                r"(?P<value>[^.!?\n]{3,240})",
                re.IGNORECASE,
            ),
            "gosto",
            MemoryKind.PREFERENCE,
            0.66,
            0.86,
        ),
        (
            re.compile(
                r"\b(?:meu computador (?:tem|usa)|meu pc (?:tem|usa))\s+"
                r"(?P<value>[^.!?\n]{3,300})",
                re.IGNORECASE,
            ),
            "computador",
            MemoryKind.FACT,
            0.78,
            0.92,
        ),
        (
            re.compile(
                r"\b(?:eu uso|costumo usar)\s+"
                r"(?P<value>[^.!?\n]{3,240})",
                re.IGNORECASE,
            ),
            "ferramenta usada",
            MemoryKind.FACT,
            0.58,
            0.82,
        ),
        (
            re.compile(
                r"\b(?:meu projeto se chama|estou trabalhando no projeto)\s+"
                r"(?P<value>[^.!?\n]{2,160})",
                re.IGNORECASE,
            ),
            "projeto atual",
            MemoryKind.PROJECT,
            0.82,
            0.93,
        ),
        (
            re.compile(
                r"\b(?:meu objetivo [ée]|quero alcançar)\s+"
                r"(?P<value>[^.!?\n]{3,300})",
                re.IGNORECASE,
            ),
            "objetivo",
            MemoryKind.GOAL,
            0.78,
            0.88,
        ),
        (
            re.compile(
                r"\b(?:sempre|normalmente|geralmente)\s+"
                r"(?P<value>[^.!?\n]{5,240})",
                re.IGNORECASE,
            ),
            "rotina",
            MemoryKind.ROUTINE,
            0.52,
            0.76,
        ),
    )

    EXPLICIT_REMEMBER = re.compile(
        r"\b(?:lembre(?:-se)?(?: de)? que|guarde que|memorize que)\s+"
        r"(?P<value>[^.!?\n]{3,500})",
        re.IGNORECASE,
    )

    def __init__(
        self,
        *,
        chat_provider: ChatProvider | None = None,
        config: MemoryExtractorConfig | None = None,
    ) -> None:
        self.chat_provider = chat_provider
        self.config = config or MemoryExtractorConfig()

    @staticmethod
    def _slug(value: str, maximum: int = 48) -> str:
        normalized = normalize_text(value)
        return normalized[:maximum].strip() or "informação"

    @staticmethod
    def _generic_key(value: str) -> str:
        digest = hashlib.sha256(
            normalize_text(value).encode("utf-8")
        ).hexdigest()[:12]
        return f"fato lembrado:{digest}"

    @classmethod
    def _is_question_like(cls, text: str) -> bool:
        cleaned = re.sub(r"\s+", " ", text).strip()
        if not cleaned:
            return True
        if "?" in cleaned:
            return True

        normalized = normalize_text(cleaned)
        return normalized.startswith(
            tuple(normalize_text(item) + " " for item in cls._QUESTION_PREFIXES)
        ) or normalized in {
            normalize_text(item).strip()
            for item in cls._QUESTION_PREFIXES
        }

    @classmethod
    def _statement_segments(cls, text: str) -> tuple[str, ...]:
        segments = tuple(
            part.strip()
            for part in re.split(r"(?<=[.!?;])\s+|[\r\n]+", text)
            if part.strip()
        )
        return tuple(
            segment
            for segment in segments
            if not cls._is_question_like(segment)
        )

    def extract(
        self,
        text: str,
        *,
        source: str = "conversation",
        source_message_id: str | None = None,
    ) -> MemoryExtractionResult:
        source_text = re.sub(r"\s+", " ", str(text or "")).strip()
        if len(source_text) < self.config.minimum_text_characters:
            return MemoryExtractionResult(
                candidates=(),
                rejected=("Mensagem curta demais.",),
                source_text=source_text,
            )

        segments = self._statement_segments(source_text)
        if not segments:
            return MemoryExtractionResult(
                candidates=(),
                rejected=("Mensagem interrogativa; nenhuma memória extraída.",),
                source_text=source_text,
            )

        candidates: list[MemoryCandidate] = []
        rejected: list[str] = []
        base_metadata: dict[str, Any] = {}
        if source_message_id:
            base_metadata["source_message_id"] = source_message_id

        for segment in segments:
            for match in self.EXPLICIT_REMEMBER.finditer(segment):
                value = match.group("value").strip(" ,;:-")
                candidates.append(
                    MemoryCandidate(
                        key=self._generic_key(value),
                        value=value,
                        kind=MemoryKind.FACT,
                        importance=0.85,
                        confidence=0.98,
                        sensitivity=MemorySensitivity.NORMAL,
                        source=source,
                        explicit=True,
                        metadata=base_metadata,
                    )
                )

            for pattern, key_prefix, kind, importance, confidence in self.PATTERNS:
                for match in pattern.finditer(segment):
                    value = match.group("value").strip(" ,;:-")
                    if len(value) < 2:
                        continue
                    key = key_prefix
                    if kind is MemoryKind.PREFERENCE:
                        key = f"{key_prefix}:{self._slug(value)}"
                    candidates.append(
                        MemoryCandidate(
                            key=key,
                            value=value,
                            kind=kind,
                            importance=importance,
                            confidence=confidence,
                            source=source,
                            explicit=False,
                            metadata=base_metadata,
                        )
                    )

        if (
            self.config.use_llm
            and self.chat_provider is not None
            and len(candidates) < self.config.maximum_candidates
        ):
            try:
                candidates.extend(
                    self._extract_with_llm(
                        " ".join(segments),
                        source=source,
                        source_message_id=source_message_id,
                    )
                )
            except Exception as error:
                rejected.append(f"Extração por LLM ignorada: {error}")

        unique: dict[tuple[str, str, str], MemoryCandidate] = {}
        for candidate in candidates:
            identity = (
                candidate.kind.value,
                candidate.normalized_key,
                normalize_text(candidate.value),
            )
            previous = unique.get(identity)
            if previous is None or candidate.confidence > previous.confidence:
                unique[identity] = candidate

        final = tuple(unique.values())[: self.config.maximum_candidates]
        return MemoryExtractionResult(
            candidates=final,
            rejected=tuple(rejected),
            source_text=source_text,
        )

    def _extract_with_llm(
        self,
        text: str,
        *,
        source: str,
        source_message_id: str | None,
    ) -> Sequence[MemoryCandidate]:
        assert self.chat_provider is not None
        prompt = """
Extraia somente fatos pessoais duradouros e explicitamente afirmados pelo
usuário. Ignore pedidos momentâneos, perguntas, opiniões do assistente,
senhas, tokens, documentos, dados financeiros e informações médicas.
Responda apenas com JSON no formato:
{"memories":[{"key":"...","value":"...","kind":"fact|preference|identity|goal|project|routine|constraint","importance":0.0,"confidence":0.0}]}
Use no máximo 5 memórias. Quando não houver nada, use {"memories":[]}.
""".strip()
        raw = self.chat_provider.chat(
            [
                {"role": "system", "content": prompt},
                {"role": "user", "content": text},
            ]
        )
        data = json.loads(raw)
        items = data.get("memories", [])
        if not isinstance(items, list):
            return ()

        candidates: list[MemoryCandidate] = []
        for item in items[:5]:
            if not isinstance(item, Mapping):
                continue
            metadata: dict[str, Any] = {"extracted_by": "llm"}
            if source_message_id:
                metadata["source_message_id"] = source_message_id
            candidates.append(
                MemoryCandidate(
                    key=str(item.get("key", "")),
                    value=str(item.get("value", "")),
                    kind=MemoryKind(str(item.get("kind", "fact"))),
                    importance=float(item.get("importance", 0.55)),
                    confidence=float(item.get("confidence", 0.75)),
                    source=source,
                    explicit=False,
                    metadata=metadata,
                )
            )
        return tuple(candidates)