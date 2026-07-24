from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Iterable, Mapping, Sequence

from llm.provider import (
    LLMConfigurationError,
    LLMMessage,
    MessageRole,
)


class ContextBuilderError(RuntimeError):
    """Erro geral ao montar o contexto enviado ao modelo."""


class ContextValidationError(ContextBuilderError):
    """Os dados usados para montar o contexto são inválidos."""


class ContextSectionKind(StrEnum):
    SYSTEM = "system"
    MEMORY = "memory"
    RAG = "rag"
    TASK = "task"
    TOOL = "tool"
    CONVERSATION = "conversation"
    USER = "user"
    CUSTOM = "custom"


@dataclass(frozen=True, slots=True)
class ContextBudget:
    """
    Orçamento aproximado de contexto.

    A contagem é deliberadamente conservadora e não depende de um tokenizer
    específico. O limite final real continua sendo aplicado pelo provedor.
    """

    maximum_tokens: int = 8_192
    reserved_completion_tokens: int = 1_024
    minimum_recent_messages: int = 4
    characters_per_token: float = 3.6

    def __post_init__(self) -> None:
        if self.maximum_tokens < 256:
            raise ContextValidationError(
                "maximum_tokens deve ser maior ou igual a 256."
            )

        if self.reserved_completion_tokens < 1:
            raise ContextValidationError(
                "reserved_completion_tokens deve ser maior ou igual a 1."
            )

        if self.reserved_completion_tokens >= self.maximum_tokens:
            raise ContextValidationError(
                "reserved_completion_tokens deve ser menor que maximum_tokens."
            )

        if self.minimum_recent_messages < 0:
            raise ContextValidationError(
                "minimum_recent_messages não pode ser negativo."
            )

        if self.characters_per_token <= 0:
            raise ContextValidationError(
                "characters_per_token deve ser maior que zero."
            )

    @property
    def prompt_token_limit(self) -> int:
        return (
            self.maximum_tokens
            - self.reserved_completion_tokens
        )


@dataclass(frozen=True, slots=True)
class ContextSection:
    kind: ContextSectionKind
    title: str
    content: str
    priority: int = 100
    required: bool = False
    source: str | None = None
    metadata: dict[str, Any] = field(
        default_factory=dict
    )

    def __post_init__(self) -> None:
        try:
            kind = ContextSectionKind(
                self.kind
            )

        except ValueError as exc:
            raise ContextValidationError(
                "Tipo de seção de contexto inválido."
            ) from exc

        title = str(
            self.title
        ).strip()
        content = str(
            self.content
        ).strip()

        if not title:
            raise ContextValidationError(
                "O título da seção não pode estar vazio."
            )

        if not content:
            raise ContextValidationError(
                "O conteúdo da seção não pode estar vazio."
            )

        if self.priority < 0:
            raise ContextValidationError(
                "priority não pode ser negativa."
            )

        source = (
            str(
                self.source
            ).strip()
            if self.source is not None
            else None
        )

        if source == "":
            source = None

        object.__setattr__(
            self,
            "kind",
            kind,
        )
        object.__setattr__(
            self,
            "title",
            title,
        )
        object.__setattr__(
            self,
            "content",
            content,
        )
        object.__setattr__(
            self,
            "source",
            source,
        )
        object.__setattr__(
            self,
            "metadata",
            dict(
                self.metadata
            ),
        )


@dataclass(frozen=True, slots=True)
class ContextBuildRequest:
    user_message: str
    system_prompt: str | None = None
    conversation: tuple[LLMMessage, ...] = ()
    sections: tuple[ContextSection, ...] = ()
    budget: ContextBudget = field(
        default_factory=ContextBudget
    )
    include_section_titles: bool = True
    deduplicate_consecutive_messages: bool = True

    def __post_init__(self) -> None:
        user_message = str(
            self.user_message
        ).strip()

        if not user_message:
            raise ContextValidationError(
                "user_message não pode estar vazio."
            )

        system_prompt = (
            str(
                self.system_prompt
            ).strip()
            if self.system_prompt is not None
            else None
        )

        if system_prompt == "":
            system_prompt = None

        conversation = tuple(
            LLMMessage.from_value(
                message
            )
            for message in self.conversation
        )

        sections = tuple(
            section
            if isinstance(
                section,
                ContextSection,
            )
            else ContextSection(
                **dict(
                    section
                )
            )
            for section in self.sections
        )

        object.__setattr__(
            self,
            "user_message",
            user_message,
        )
        object.__setattr__(
            self,
            "system_prompt",
            system_prompt,
        )
        object.__setattr__(
            self,
            "conversation",
            conversation,
        )
        object.__setattr__(
            self,
            "sections",
            sections,
        )


@dataclass(frozen=True, slots=True)
class ContextBuildResult:
    messages: tuple[LLMMessage, ...]
    estimated_prompt_tokens: int
    prompt_token_limit: int
    included_sections: tuple[str, ...]
    omitted_sections: tuple[str, ...]
    omitted_conversation_messages: int
    truncated: bool
    metadata: dict[str, Any] = field(
        default_factory=dict
    )

    def to_dict(
        self,
    ) -> dict[str, Any]:
        return {
            "messages": [
                message.to_dict(
                    include_metadata=True
                )
                for message in self.messages
            ],
            "estimated_prompt_tokens": self.estimated_prompt_tokens,
            "prompt_token_limit": self.prompt_token_limit,
            "included_sections": list(
                self.included_sections
            ),
            "omitted_sections": list(
                self.omitted_sections
            ),
            "omitted_conversation_messages": (
                self.omitted_conversation_messages
            ),
            "truncated": self.truncated,
            "metadata": dict(
                self.metadata
            ),
        }


class ContextBuilder:
    """
    Monta o contexto do Alfred de forma previsível e limitada.

    Ordem final:
    1. prompt de sistema;
    2. seções estruturadas, como memória, RAG, tarefa e ferramentas;
    3. histórico recente da conversa;
    4. nova mensagem do usuário.

    Se o orçamento for excedido:
    - seções opcionais de menor prioridade são removidas primeiro;
    - o histórico mais antigo é removido depois;
    - seções obrigatórias e a mensagem atual são preservadas;
    - textos individuais muito grandes são truncados conservadoramente.
    """

    _SECTION_ORDER: dict[
        ContextSectionKind,
        int,
    ] = {
        ContextSectionKind.SYSTEM: 0,
        ContextSectionKind.TASK: 10,
        ContextSectionKind.MEMORY: 20,
        ContextSectionKind.RAG: 30,
        ContextSectionKind.TOOL: 40,
        ContextSectionKind.CONVERSATION: 50,
        ContextSectionKind.USER: 60,
        ContextSectionKind.CUSTOM: 70,
    }

    def __init__(
        self,
        *,
        default_system_prompt: str | None = None,
        default_budget: ContextBudget | None = None,
    ) -> None:
        self.default_system_prompt = (
            str(
                default_system_prompt
            ).strip()
            if default_system_prompt is not None
            else None
        )

        if self.default_system_prompt == "":
            self.default_system_prompt = None

        self.default_budget = (
            default_budget
            if default_budget is not None
            else ContextBudget()
        )

    @staticmethod
    def estimate_tokens(
        text: str,
        *,
        characters_per_token: float = 3.6,
    ) -> int:
        if characters_per_token <= 0:
            raise ContextValidationError(
                "characters_per_token deve ser maior que zero."
            )

        normalized = str(
            text
        )

        if not normalized:
            return 0

        # Pequena margem fixa para estrutura e marcações da mensagem.
        return max(
            1,
            int(
                len(
                    normalized
                )
                / characters_per_token
            )
            + 4,
        )

    @classmethod
    def estimate_message_tokens(
        cls,
        message: LLMMessage,
        *,
        characters_per_token: float = 3.6,
    ) -> int:
        return (
            cls.estimate_tokens(
                message.content,
                characters_per_token=characters_per_token,
            )
            + 4
        )

    @classmethod
    def estimate_messages_tokens(
        cls,
        messages: Sequence[LLMMessage],
        *,
        characters_per_token: float = 3.6,
    ) -> int:
        return sum(
            cls.estimate_message_tokens(
                message,
                characters_per_token=characters_per_token,
            )
            for message in messages
        )

    @staticmethod
    def _deduplicate_consecutive(
        messages: Sequence[LLMMessage],
    ) -> tuple[LLMMessage, ...]:
        deduplicated: list[
            LLMMessage
        ] = []

        for message in messages:
            if deduplicated:
                previous = deduplicated[
                    -1
                ]

                if (
                    previous.role == message.role
                    and previous.content.strip()
                    == message.content.strip()
                ):
                    continue

            deduplicated.append(
                message
            )

        return tuple(
            deduplicated
        )

    @staticmethod
    def _truncate_text(
        text: str,
        *,
        maximum_tokens: int,
        characters_per_token: float,
    ) -> str:
        if maximum_tokens < 1:
            return ""

        approximate_characters = max(
            32,
            int(
                maximum_tokens
                * characters_per_token
            ),
        )

        if len(
            text
        ) <= approximate_characters:
            return text

        marker = (
            "\n\n[conteúdo truncado para respeitar "
            "o limite de contexto]"
        )
        keep = max(
            1,
            approximate_characters
            - len(
                marker
            ),
        )

        return (
            text[
                :keep
            ].rstrip()
            + marker
        )

    @staticmethod
    def _section_text(
        section: ContextSection,
        *,
        include_title: bool,
    ) -> str:
        source_line = (
            f"\nFonte: {section.source}"
            if section.source is not None
            else ""
        )

        if not include_title:
            return (
                section.content
                + source_line
            )

        return (
            f"## {section.title}\n"
            f"{section.content}"
            f"{source_line}"
        )

    @classmethod
    def _section_sort_key(
        cls,
        section: ContextSection,
    ) -> tuple[int, int, str]:
        return (
            section.priority,
            cls._SECTION_ORDER.get(
                section.kind,
                999,
            ),
            section.title.casefold(),
        )

    @staticmethod
    def _section_role(
        section: ContextSection,
    ) -> MessageRole:
        if section.kind == ContextSectionKind.SYSTEM:
            return MessageRole.SYSTEM

        if section.kind == ContextSectionKind.TOOL:
            return MessageRole.TOOL

        return MessageRole.SYSTEM

    def _build_section_message(
        self,
        section: ContextSection,
        *,
        include_title: bool,
    ) -> LLMMessage:
        return LLMMessage(
            role=self._section_role(
                section
            ),
            content=self._section_text(
                section,
                include_title=include_title,
            ),
            metadata={
                "context_section": section.title,
                "context_kind": section.kind.value,
                "context_priority": section.priority,
                "context_required": section.required,
                "context_source": section.source,
                **section.metadata,
            },
        )

    def _fit_required_message(
        self,
        message: LLMMessage,
        *,
        remaining_tokens: int,
        budget: ContextBudget,
    ) -> LLMMessage:
        if remaining_tokens < 1:
            raise ContextBuilderError(
                "O orçamento é insuficiente para uma mensagem obrigatória."
            )

        estimated = self.estimate_message_tokens(
            message,
            characters_per_token=budget.characters_per_token,
        )

        if estimated <= remaining_tokens:
            return message

        truncated_content = self._truncate_text(
            message.content,
            maximum_tokens=max(
                1,
                remaining_tokens - 4,
            ),
            characters_per_token=budget.characters_per_token,
        )

        if not truncated_content.strip():
            raise ContextBuilderError(
                "O orçamento é insuficiente para preservar "
                "uma mensagem obrigatória."
            )

        return LLMMessage(
            role=message.role,
            content=truncated_content,
            name=message.name,
            tool_call_id=message.tool_call_id,
            metadata={
                **message.metadata,
                "context_truncated": True,
            },
        )

    def build(
        self,
        build_request: ContextBuildRequest,
    ) -> ContextBuildResult:
        if not isinstance(
            build_request,
            ContextBuildRequest,
        ):
            raise ContextValidationError(
                "build_request deve ser uma instância de ContextBuildRequest."
            )

        budget = build_request.budget
        limit = budget.prompt_token_limit

        system_prompt = (
            build_request.system_prompt
            or self.default_system_prompt
        )

        conversation = build_request.conversation

        if build_request.deduplicate_consecutive_messages:
            conversation = self._deduplicate_consecutive(
                conversation
            )

        # A nova mensagem do usuário é sempre montada separadamente.
        user_message = LLMMessage(
            role=MessageRole.USER,
            content=build_request.user_message,
            metadata={
                "current_user_message": True,
            },
        )

        system_message = (
            LLMMessage(
                role=MessageRole.SYSTEM,
                content=system_prompt,
                metadata={
                    "base_system_prompt": True,
                },
            )
            if system_prompt is not None
            else None
        )

        required_sections = sorted(
            (
                section
                for section in build_request.sections
                if section.required
            ),
            key=self._section_sort_key,
        )
        optional_sections = sorted(
            (
                section
                for section in build_request.sections
                if not section.required
            ),
            key=self._section_sort_key,
        )

        included: list[
            LLMMessage
        ] = []
        included_sections: list[
            str
        ] = []
        omitted_sections: list[
            str
        ] = []
        truncated = False

        # Reserva a mensagem atual antes de qualquer conteúdo opcional.
        user_tokens = self.estimate_message_tokens(
            user_message,
            characters_per_token=budget.characters_per_token,
        )

        if user_tokens > limit:
            user_message = self._fit_required_message(
                user_message,
                remaining_tokens=limit,
                budget=budget,
            )
            user_tokens = self.estimate_message_tokens(
                user_message,
                characters_per_token=budget.characters_per_token,
            )
            truncated = True

        used_tokens = user_tokens

        if system_message is not None:
            remaining = (
                limit
                - used_tokens
            )
            fitted = self._fit_required_message(
                system_message,
                remaining_tokens=remaining,
                budget=budget,
            )

            if fitted.content != system_message.content:
                truncated = True

            included.append(
                fitted
            )
            used_tokens += self.estimate_message_tokens(
                fitted,
                characters_per_token=budget.characters_per_token,
            )

        for section in required_sections:
            message = self._build_section_message(
                section,
                include_title=build_request.include_section_titles,
            )
            remaining = (
                limit
                - used_tokens
            )
            fitted = self._fit_required_message(
                message,
                remaining_tokens=remaining,
                budget=budget,
            )

            if fitted.content != message.content:
                truncated = True

            included.append(
                fitted
            )
            included_sections.append(
                section.title
            )
            used_tokens += self.estimate_message_tokens(
                fitted,
                characters_per_token=budget.characters_per_token,
            )

        for section in optional_sections:
            message = self._build_section_message(
                section,
                include_title=build_request.include_section_titles,
            )
            message_tokens = self.estimate_message_tokens(
                message,
                characters_per_token=budget.characters_per_token,
            )

            if (
                used_tokens
                + message_tokens
                <= limit
            ):
                included.append(
                    message
                )
                included_sections.append(
                    section.title
                )
                used_tokens += message_tokens
            else:
                omitted_sections.append(
                    section.title
                )
                truncated = True

        # Mantém as mensagens mais recentes. O histórico é inserido em ordem
        # cronológica depois de selecionar da direita para a esquerda.
        selected_history_reversed: list[
            LLMMessage
        ] = []
        omitted_history = 0

        for index, message in enumerate(
            reversed(
                conversation
            )
        ):
            message_tokens = self.estimate_message_tokens(
                message,
                characters_per_token=budget.characters_per_token,
            )
            must_keep_recent = (
                index
                < budget.minimum_recent_messages
            )

            if (
                used_tokens
                + message_tokens
                <= limit
            ):
                selected_history_reversed.append(
                    message
                )
                used_tokens += message_tokens
                continue

            if must_keep_recent:
                remaining = (
                    limit
                    - used_tokens
                )

                if remaining > 8:
                    fitted = self._fit_required_message(
                        message,
                        remaining_tokens=remaining,
                        budget=budget,
                    )
                    selected_history_reversed.append(
                        fitted
                    )
                    used_tokens += self.estimate_message_tokens(
                        fitted,
                        characters_per_token=budget.characters_per_token,
                    )
                    truncated = True
                else:
                    omitted_history += 1
                    truncated = True

                continue

            omitted_history += 1
            truncated = True

        selected_history = list(
            reversed(
                selected_history_reversed
            )
        )

        final_messages = (
            *included,
            *selected_history,
            user_message,
        )

        estimated_tokens = self.estimate_messages_tokens(
            final_messages,
            characters_per_token=budget.characters_per_token,
        )

        if estimated_tokens > limit:
            # Salvaguarda contra arredondamentos ou margens extras.
            raise ContextBuilderError(
                "O contexto final excedeu o orçamento estimado."
            )

        return ContextBuildResult(
            messages=tuple(
                final_messages
            ),
            estimated_prompt_tokens=estimated_tokens,
            prompt_token_limit=limit,
            included_sections=tuple(
                included_sections
            ),
            omitted_sections=tuple(
                omitted_sections
            ),
            omitted_conversation_messages=omitted_history,
            truncated=truncated,
            metadata={
                "conversation_messages_received": len(
                    conversation
                ),
                "conversation_messages_included": len(
                    selected_history
                ),
                "required_sections": len(
                    required_sections
                ),
                "optional_sections": len(
                    optional_sections
                ),
                "reserved_completion_tokens": (
                    budget.reserved_completion_tokens
                ),
                "maximum_tokens": budget.maximum_tokens,
            },
        )

    def build_messages(
        self,
        *,
        user_message: str,
        system_prompt: str | None = None,
        conversation: Sequence[
            LLMMessage | Mapping[str, Any] | object
        ] = (),
        sections: Iterable[ContextSection] = (),
        budget: ContextBudget | None = None,
    ) -> tuple[LLMMessage, ...]:
        result = self.build(
            ContextBuildRequest(
                user_message=user_message,
                system_prompt=system_prompt,
                conversation=tuple(
                    LLMMessage.from_value(
                        message
                    )
                    for message in conversation
                ),
                sections=tuple(
                    sections
                ),
                budget=(
                    budget
                    if budget is not None
                    else self.default_budget
                ),
            )
        )

        return result.messages

    @staticmethod
    def memory_section(
        content: str,
        *,
        title: str = "Memória relevante",
        priority: int = 20,
        required: bool = False,
        source: str | None = None,
    ) -> ContextSection:
        return ContextSection(
            kind=ContextSectionKind.MEMORY,
            title=title,
            content=content,
            priority=priority,
            required=required,
            source=source,
        )

    @staticmethod
    def rag_section(
        content: str,
        *,
        title: str = "Contexto recuperado",
        priority: int = 30,
        required: bool = False,
        source: str | None = None,
    ) -> ContextSection:
        return ContextSection(
            kind=ContextSectionKind.RAG,
            title=title,
            content=content,
            priority=priority,
            required=required,
            source=source,
        )

    @staticmethod
    def task_section(
        content: str,
        *,
        title: str = "Tarefa atual",
        priority: int = 10,
        required: bool = True,
        source: str | None = None,
    ) -> ContextSection:
        return ContextSection(
            kind=ContextSectionKind.TASK,
            title=title,
            content=content,
            priority=priority,
            required=required,
            source=source,
        )

    @staticmethod
    def tool_section(
        content: str,
        *,
        title: str = "Ferramentas disponíveis",
        priority: int = 40,
        required: bool = False,
        source: str | None = None,
    ) -> ContextSection:
        return ContextSection(
            kind=ContextSectionKind.TOOL,
            title=title,
            content=content,
            priority=priority,
            required=required,
            source=source,
        )