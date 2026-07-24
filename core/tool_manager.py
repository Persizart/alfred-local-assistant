from __future__ import annotations

import inspect
import json
import traceback
import uuid
from dataclasses import asdict, dataclass, field, is_dataclass
from datetime import datetime, timezone
from typing import Any, Callable, Iterable, Mapping, Protocol

from core.planning import RiskLevel


class ToolManagerError(RuntimeError):
    """Erro geral do registro ou da execução de ferramentas."""


class ToolRegistrationError(ToolManagerError):
    """Erro ao registrar ou remover uma ferramenta."""


class ToolNotFoundError(ToolManagerError):
    """A ferramenta solicitada não está registrada."""


class ToolValidationError(ToolManagerError):
    """Os argumentos ou o contexto da chamada são inválidos."""


class ToolPermissionError(ToolManagerError):
    """A chamada foi bloqueada por falta de autorização."""


class ToolInvocationError(ToolManagerError):
    """A ferramenta falhou durante a execução."""


def _utc_now() -> str:
    return datetime.now(
        timezone.utc
    ).isoformat(
        timespec="seconds"
    )


def _clean_text(
    value: Any,
    *,
    field_name: str,
    required: bool = True,
) -> str:
    if value is None:
        if required:
            raise ToolValidationError(
                f"O campo '{field_name}' é obrigatório."
            )

        return ""

    text = str(
        value
    ).strip()

    if required and not text:
        raise ToolValidationError(
            f"O campo '{field_name}' não pode estar vazio."
        )

    return text


def _json_safe(
    value: Any,
) -> Any:
    """
    Converte resultados comuns para uma estrutura serializável em JSON.

    O retorno original da ferramenta continua disponível em ToolResult.output.
    Esta função é usada apenas em relatórios, persistência e auditoria.
    """

    if value is None or isinstance(
        value,
        (
            str,
            int,
            float,
            bool,
        ),
    ):
        return value

    if is_dataclass(
        value
    ):
        return _json_safe(
            asdict(
                value
            )
        )

    if isinstance(
        value,
        Mapping,
    ):
        return {
            str(key): _json_safe(
                item
            )
            for key, item in value.items()
        }

    if isinstance(
        value,
        (
            list,
            tuple,
            set,
            frozenset,
        ),
    ):
        return [
            _json_safe(
                item
            )
            for item in value
        ]

    if hasattr(
        value,
        "to_dict",
    ) and callable(
        value.to_dict
    ):
        try:
            return _json_safe(
                value.to_dict()
            )

        except Exception:
            pass

    return str(
        value
    )


def _copy_json_object(
    value: Mapping[str, Any] | None,
    *,
    field_name: str,
) -> dict[str, Any]:
    if value is None:
        return {}

    if not isinstance(
        value,
        Mapping,
    ):
        raise ToolValidationError(
            f"O campo '{field_name}' deve ser um objeto."
        )

    try:
        encoded = json.dumps(
            value,
            ensure_ascii=False,
            default=_json_safe,
        )

        decoded = json.loads(
            encoded
        )

    except (
        TypeError,
        ValueError,
        json.JSONDecodeError,
    ) as error:
        raise ToolValidationError(
            f"O campo '{field_name}' não pode ser serializado em JSON."
        ) from error

    if not isinstance(
        decoded,
        dict,
    ):
        raise ToolValidationError(
            f"O campo '{field_name}' deve ser um objeto."
        )

    return decoded


class ArgumentValidator(Protocol):
    def __call__(
        self,
        arguments: dict[str, Any],
    ) -> None:
        """Lança uma exceção quando os argumentos são inválidos."""


class ToolHandler(Protocol):
    def __call__(
        self,
        **kwargs: Any,
    ) -> Any:
        """Executa a ferramenta com argumentos nomeados."""


@dataclass(frozen=True, slots=True)
class ToolExecutionContext:
    """
    Contexto seguro de uma chamada.

    confirmation_granted somente informa que o fluxo externo de permissões
    aprovou esta chamada específica. O ToolManager não cria autorizações.
    """

    agent: str
    plan_id: str | None = None
    step_id: str | None = None
    user_request: str | None = None
    online_available: bool = True
    confirmation_granted: bool = False
    authorization_id: str | None = None
    metadata: dict[str, Any] = field(
        default_factory=dict
    )

    def __post_init__(self) -> None:
        agent = _clean_text(
            self.agent,
            field_name="agent",
        )

        plan_id = (
            _clean_text(
                self.plan_id,
                field_name="plan_id",
            )
            if self.plan_id is not None
            else None
        )

        step_id = (
            _clean_text(
                self.step_id,
                field_name="step_id",
            )
            if self.step_id is not None
            else None
        )

        authorization_id = (
            _clean_text(
                self.authorization_id,
                field_name="authorization_id",
            )
            if self.authorization_id is not None
            else None
        )

        user_request = (
            str(
                self.user_request
            ).strip()
            if self.user_request is not None
            else None
        )

        metadata = _copy_json_object(
            self.metadata,
            field_name="metadata",
        )

        object.__setattr__(
            self,
            "agent",
            agent,
        )
        object.__setattr__(
            self,
            "plan_id",
            plan_id,
        )
        object.__setattr__(
            self,
            "step_id",
            step_id,
        )
        object.__setattr__(
            self,
            "authorization_id",
            authorization_id,
        )
        object.__setattr__(
            self,
            "user_request",
            user_request,
        )
        object.__setattr__(
            self,
            "metadata",
            metadata,
        )


@dataclass(frozen=True, slots=True)
class ToolDescriptor:
    name: str
    description: str
    handler: Callable[..., Any]
    risk_level: RiskLevel = RiskLevel.LOW
    requires_confirmation: bool = False
    allowed_agents: frozenset[str] = frozenset()
    requires_online: bool = False
    enabled: bool = True
    sensitive_parameters: frozenset[str] = frozenset()
    validator: ArgumentValidator | None = None
    tags: frozenset[str] = frozenset()
    metadata: dict[str, Any] = field(
        default_factory=dict
    )

    def __post_init__(self) -> None:
        name = _clean_text(
            self.name,
            field_name="name",
        )

        description = _clean_text(
            self.description,
            field_name="description",
        )

        if not callable(
            self.handler
        ):
            raise ToolRegistrationError(
                f"O handler da ferramenta '{name}' não é chamável."
            )

        try:
            risk_level = RiskLevel(
                self.risk_level
            )

        except ValueError as error:
            raise ToolRegistrationError(
                f"O risco da ferramenta '{name}' é inválido."
            ) from error

        allowed_agents = frozenset(
            str(
                item
            ).strip()
            for item in self.allowed_agents
            if str(
                item
            ).strip()
        )

        sensitive_parameters = frozenset(
            str(
                item
            ).strip()
            for item in self.sensitive_parameters
            if str(
                item
            ).strip()
        )

        tags = frozenset(
            str(
                item
            ).strip()
            for item in self.tags
            if str(
                item
            ).strip()
        )

        requires_confirmation = bool(
            self.requires_confirmation
        )

        if risk_level in {
            RiskLevel.HIGH,
            RiskLevel.CRITICAL,
        }:
            requires_confirmation = True

        if (
            self.validator is not None
            and not callable(
                self.validator
            )
        ):
            raise ToolRegistrationError(
                f"O validador da ferramenta '{name}' não é chamável."
            )

        metadata = _copy_json_object(
            self.metadata,
            field_name="metadata",
        )

        object.__setattr__(
            self,
            "name",
            name,
        )
        object.__setattr__(
            self,
            "description",
            description,
        )
        object.__setattr__(
            self,
            "risk_level",
            risk_level,
        )
        object.__setattr__(
            self,
            "requires_confirmation",
            requires_confirmation,
        )
        object.__setattr__(
            self,
            "allowed_agents",
            allowed_agents,
        )
        object.__setattr__(
            self,
            "sensitive_parameters",
            sensitive_parameters,
        )
        object.__setattr__(
            self,
            "tags",
            tags,
        )
        object.__setattr__(
            self,
            "metadata",
            metadata,
        )

    def permits_agent(
        self,
        agent: str,
    ) -> bool:
        return (
            not self.allowed_agents
            or agent in self.allowed_agents
        )

    def public_schema(self) -> dict[str, Any]:
        """
        Retorna metadados públicos sem expor o handler Python.
        """

        return {
            "name": self.name,
            "description": self.description,
            "risk_level": self.risk_level.value,
            "requires_confirmation": self.requires_confirmation,
            "allowed_agents": sorted(
                self.allowed_agents
            ),
            "requires_online": self.requires_online,
            "enabled": self.enabled,
            "tags": sorted(
                self.tags
            ),
            "parameters": self.parameter_schema(),
            "metadata": _json_safe(
                self.metadata
            ),
        }

    def parameter_schema(self) -> dict[str, Any]:
        """
        Produz um schema simples a partir da assinatura do handler.

        O schema não substitui validação de segurança específica.
        """

        try:
            signature = inspect.signature(
                self.handler
            )

        except (
            TypeError,
            ValueError,
        ):
            return {
                "type": "object",
                "properties": {},
                "required": [],
                "accepts_arbitrary_arguments": True,
            }

        properties: dict[
            str,
            dict[str, Any],
        ] = {}
        required: list[
            str
        ] = []
        accepts_arbitrary_arguments = False

        for parameter in signature.parameters.values():
            if parameter.kind == inspect.Parameter.VAR_KEYWORD:
                accepts_arbitrary_arguments = True
                continue

            if parameter.kind in {
                inspect.Parameter.POSITIONAL_ONLY,
                inspect.Parameter.VAR_POSITIONAL,
            }:
                continue

            property_data: dict[
                str,
                Any,
            ] = {}

            if parameter.annotation is not inspect.Parameter.empty:
                property_data[
                    "annotation"
                ] = getattr(
                    parameter.annotation,
                    "__name__",
                    str(
                        parameter.annotation
                    ),
                )

            if parameter.default is inspect.Parameter.empty:
                required.append(
                    parameter.name
                )
            else:
                property_data[
                    "default"
                ] = _json_safe(
                    parameter.default
                )

            if parameter.name in self.sensitive_parameters:
                property_data[
                    "sensitive"
                ] = True

            properties[
                parameter.name
            ] = property_data

        return {
            "type": "object",
            "properties": properties,
            "required": required,
            "accepts_arbitrary_arguments": (
                accepts_arbitrary_arguments
            ),
        }


@dataclass(frozen=True, slots=True)
class ToolCall:
    call_id: str
    tool_name: str
    arguments: dict[str, Any]
    context: ToolExecutionContext
    created_at: str = field(
        default_factory=_utc_now
    )

    def __post_init__(self) -> None:
        call_id = _clean_text(
            self.call_id,
            field_name="call_id",
        )

        tool_name = _clean_text(
            self.tool_name,
            field_name="tool_name",
        )

        arguments = _copy_json_object(
            self.arguments,
            field_name="arguments",
        )

        object.__setattr__(
            self,
            "call_id",
            call_id,
        )
        object.__setattr__(
            self,
            "tool_name",
            tool_name,
        )
        object.__setattr__(
            self,
            "arguments",
            arguments,
        )


@dataclass(slots=True)
class ToolResult:
    call_id: str
    tool_name: str
    success: bool
    output: Any = None
    error: str | None = None
    started_at: str = field(
        default_factory=_utc_now
    )
    finished_at: str | None = None
    duration_seconds: float | None = None
    metadata: dict[str, Any] = field(
        default_factory=dict
    )

    def to_dict(
        self,
    ) -> dict[str, Any]:
        return {
            "call_id": self.call_id,
            "tool_name": self.tool_name,
            "success": self.success,
            "output": _json_safe(
                self.output
            ),
            "error": self.error,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "duration_seconds": self.duration_seconds,
            "metadata": _json_safe(
                self.metadata
            ),
        }

    def to_json(
        self,
        *,
        indent: int | None = 2,
    ) -> str:
        return json.dumps(
            self.to_dict(),
            ensure_ascii=False,
            indent=indent,
        )


class ToolRegistry:
    """Registro central de ferramentas concretas."""

    def __init__(
        self,
        tools: Iterable[ToolDescriptor] | None = None,
    ) -> None:
        self._tools: dict[
            str,
            ToolDescriptor,
        ] = {}

        if tools is not None:
            for tool in tools:
                self.register(
                    tool
                )

    def register(
        self,
        descriptor: ToolDescriptor,
        *,
        replace: bool = False,
    ) -> None:
        if not isinstance(
            descriptor,
            ToolDescriptor,
        ):
            raise ToolRegistrationError(
                "descriptor deve ser uma instância de ToolDescriptor."
            )

        if (
            descriptor.name in self._tools
            and not replace
        ):
            raise ToolRegistrationError(
                f"A ferramenta '{descriptor.name}' já está registrada."
            )

        self._tools[
            descriptor.name
        ] = descriptor

    def register_handler(
        self,
        *,
        name: str,
        description: str,
        handler: Callable[..., Any],
        risk_level: RiskLevel = RiskLevel.LOW,
        requires_confirmation: bool = False,
        allowed_agents: Iterable[str] = (),
        requires_online: bool = False,
        enabled: bool = True,
        sensitive_parameters: Iterable[str] = (),
        validator: ArgumentValidator | None = None,
        tags: Iterable[str] = (),
        metadata: Mapping[str, Any] | None = None,
        replace: bool = False,
    ) -> ToolDescriptor:
        descriptor = ToolDescriptor(
            name=name,
            description=description,
            handler=handler,
            risk_level=risk_level,
            requires_confirmation=requires_confirmation,
            allowed_agents=frozenset(
                allowed_agents
            ),
            requires_online=requires_online,
            enabled=enabled,
            sensitive_parameters=frozenset(
                sensitive_parameters
            ),
            validator=validator,
            tags=frozenset(
                tags
            ),
            metadata=dict(
                metadata or {}
            ),
        )

        self.register(
            descriptor,
            replace=replace,
        )

        return descriptor

    def unregister(
        self,
        name: str,
    ) -> ToolDescriptor:
        name = _clean_text(
            name,
            field_name="name",
        )

        try:
            return self._tools.pop(
                name
            )

        except KeyError as error:
            raise ToolNotFoundError(
                f"A ferramenta '{name}' não está registrada."
            ) from error

    def get(
        self,
        name: str,
    ) -> ToolDescriptor:
        name = _clean_text(
            name,
            field_name="name",
        )

        try:
            return self._tools[
                name
            ]

        except KeyError as error:
            raise ToolNotFoundError(
                f"A ferramenta '{name}' não está registrada."
            ) from error

    def names(
        self,
        *,
        enabled_only: bool = True,
    ) -> tuple[str, ...]:
        return tuple(
            tool.name
            for tool in self.list(
                enabled_only=enabled_only
            )
        )

    def list(
        self,
        *,
        enabled_only: bool = True,
    ) -> tuple[ToolDescriptor, ...]:
        tools = [
            tool
            for tool in self._tools.values()
            if (
                tool.enabled
                or not enabled_only
            )
        ]

        tools.sort(
            key=lambda tool: (
                tool.risk_level.value,
                tool.name,
            )
        )

        return tuple(
            tools
        )

    def schemas(
        self,
        *,
        enabled_only: bool = True,
    ) -> tuple[dict[str, Any], ...]:
        return tuple(
            tool.public_schema()
            for tool in self.list(
                enabled_only=enabled_only
            )
        )


class ToolManager:
    """
    Prepara, valida e executa chamadas de ferramentas.

    Segurança:
    - não registra handlers que não sejam chamáveis;
    - bloqueia ferramentas desativadas;
    - restringe agentes quando configurado;
    - bloqueia ferramentas online sem conectividade;
    - exige confirmação para risco alto/crítico;
    - valida a assinatura antes da execução;
    - não inclui valores sensíveis em relatórios.
    """

    def __init__(
        self,
        registry: ToolRegistry | None = None,
        *,
        raise_handler_errors: bool = False,
        include_tracebacks: bool = False,
    ) -> None:
        self.registry = (
            registry
            if registry is not None
            else ToolRegistry()
        )
        self.raise_handler_errors = bool(
            raise_handler_errors
        )
        self.include_tracebacks = bool(
            include_tracebacks
        )

    def prepare_call(
        self,
        *,
        tool_name: str,
        arguments: Mapping[str, Any] | None,
        context: ToolExecutionContext,
    ) -> ToolCall:
        if not isinstance(
            context,
            ToolExecutionContext,
        ):
            raise ToolValidationError(
                "context deve ser uma instância de ToolExecutionContext."
            )

        call = ToolCall(
            call_id=uuid.uuid4().hex,
            tool_name=tool_name,
            arguments=dict(
                arguments or {}
            ),
            context=context,
        )

        self.validate_call(
            call
        )

        return call

    def validate_call(
        self,
        call: ToolCall,
    ) -> ToolDescriptor:
        if not isinstance(
            call,
            ToolCall,
        ):
            raise ToolValidationError(
                "call deve ser uma instância de ToolCall."
            )

        descriptor = self.registry.get(
            call.tool_name
        )

        if not descriptor.enabled:
            raise ToolPermissionError(
                f"A ferramenta '{descriptor.name}' está desativada."
            )

        if not descriptor.permits_agent(
            call.context.agent
        ):
            raise ToolPermissionError(
                f"O agente '{call.context.agent}' não pode usar "
                f"a ferramenta '{descriptor.name}'."
            )

        if (
            descriptor.requires_online
            and not call.context.online_available
        ):
            raise ToolPermissionError(
                f"A ferramenta '{descriptor.name}' exige conexão com a internet."
            )

        if (
            descriptor.requires_confirmation
            and not call.context.confirmation_granted
        ):
            raise ToolPermissionError(
                f"A ferramenta '{descriptor.name}' exige confirmação "
                "do usuário."
            )

        self._validate_signature(
            descriptor,
            call.arguments,
        )

        if descriptor.validator is not None:
            try:
                descriptor.validator(
                    dict(
                        call.arguments
                    )
                )

            except ToolManagerError:
                raise

            except Exception as error:
                raise ToolValidationError(
                    f"Os argumentos da ferramenta '{descriptor.name}' "
                    f"foram rejeitados: {error}"
                ) from error

        return descriptor

    @staticmethod
    def _validate_signature(
        descriptor: ToolDescriptor,
        arguments: dict[str, Any],
    ) -> None:
        try:
            signature = inspect.signature(
                descriptor.handler
            )

        except (
            TypeError,
            ValueError,
        ):
            return

        try:
            signature.bind(
                **arguments
            )

        except TypeError as error:
            raise ToolValidationError(
                f"Argumentos inválidos para a ferramenta "
                f"'{descriptor.name}': {error}"
            ) from error

    @staticmethod
    def _redacted_arguments(
        descriptor: ToolDescriptor,
        arguments: Mapping[str, Any],
    ) -> dict[str, Any]:
        return {
            key: (
                "[REDACTED]"
                if key in descriptor.sensitive_parameters
                else _json_safe(
                    value
                )
            )
            for key, value in arguments.items()
        }

    def describe_call(
        self,
        call: ToolCall,
    ) -> dict[str, Any]:
        descriptor = self.registry.get(
            call.tool_name
        )

        return {
            "call_id": call.call_id,
            "tool_name": descriptor.name,
            "description": descriptor.description,
            "risk_level": descriptor.risk_level.value,
            "requires_confirmation": (
                descriptor.requires_confirmation
            ),
            "agent": call.context.agent,
            "plan_id": call.context.plan_id,
            "step_id": call.context.step_id,
            "arguments": self._redacted_arguments(
                descriptor,
                call.arguments,
            ),
            "created_at": call.created_at,
        }

    def execute_call(
        self,
        call: ToolCall,
    ) -> ToolResult:
        descriptor = self.validate_call(
            call
        )

        started_datetime = datetime.now(
            timezone.utc
        )

        result = ToolResult(
            call_id=call.call_id,
            tool_name=descriptor.name,
            success=False,
            started_at=started_datetime.isoformat(
                timespec="seconds"
            ),
            metadata={
                "agent": call.context.agent,
                "plan_id": call.context.plan_id,
                "step_id": call.context.step_id,
                "risk_level": descriptor.risk_level.value,
                "authorization_id": (
                    call.context.authorization_id
                ),
                "arguments": self._redacted_arguments(
                    descriptor,
                    call.arguments,
                ),
            },
        )

        try:
            output = descriptor.handler(
                **call.arguments
            )

        except Exception as error:
            finished_datetime = datetime.now(
                timezone.utc
            )

            result.success = False
            result.error = (
                f"{type(error).__name__}: {error}"
            )
            result.finished_at = finished_datetime.isoformat(
                timespec="seconds"
            )
            result.duration_seconds = max(
                0.0,
                (
                    finished_datetime
                    - started_datetime
                ).total_seconds(),
            )

            if self.include_tracebacks:
                result.metadata[
                    "traceback"
                ] = traceback.format_exc()

            if self.raise_handler_errors:
                raise ToolInvocationError(
                    f"A ferramenta '{descriptor.name}' falhou: {error}"
                ) from error

            return result

        finished_datetime = datetime.now(
            timezone.utc
        )

        result.success = True
        result.output = output
        result.error = None
        result.finished_at = finished_datetime.isoformat(
            timespec="seconds"
        )
        result.duration_seconds = max(
            0.0,
            (
                finished_datetime
                - started_datetime
            ).total_seconds(),
        )

        return result

    def invoke(
        self,
        *,
        tool_name: str,
        arguments: Mapping[str, Any] | None,
        context: ToolExecutionContext,
    ) -> ToolResult:
        call = self.prepare_call(
            tool_name=tool_name,
            arguments=arguments,
            context=context,
        )

        return self.execute_call(
            call
        )

    def status_report(
        self,
    ) -> str:
        tools = self.registry.list(
            enabled_only=False
        )

        if not tools:
            return "Nenhuma ferramenta registrada."

        lines = [
            "Ferramentas registradas:",
        ]

        for tool in tools:
            state = (
                "ativa"
                if tool.enabled
                else "desativada"
            )

            confirmation = (
                "sim"
                if tool.requires_confirmation
                else "não"
            )

            agents = (
                ", ".join(
                    sorted(
                        tool.allowed_agents
                    )
                )
                if tool.allowed_agents
                else "todos"
            )

            lines.append(
                f"- {tool.name}: estado={state}; "
                f"risco={tool.risk_level.value}; "
                f"confirmação={confirmation}; "
                f"agentes={agents}"
            )

        return "\n".join(
            lines
        )