from __future__ import annotations

import hashlib
import hmac
import json
import secrets
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from enum import StrEnum
from typing import Any, Iterable, Mapping

from core.planning import RiskLevel


class PermissionManagerError(RuntimeError):
    """Erro geral do controle central de permissões."""


class PermissionValidationError(PermissionManagerError):
    """A solicitação ou autorização recebida é inválida."""


class PermissionDeniedError(PermissionManagerError):
    """A ação foi negada ou não possui autorização válida."""


class AuthorizationExpiredError(PermissionDeniedError):
    """A autorização existe, mas já expirou."""


class AuthorizationMismatchError(PermissionDeniedError):
    """A autorização não pertence exatamente à ação solicitada."""


class PermissionDecision(StrEnum):
    ALLOW = "allow"
    REQUIRE_CONFIRMATION = "require_confirmation"
    DENY = "deny"


class PermissionRequestStatus(StrEnum):
    PENDING = "pending"
    APPROVED = "approved"
    DENIED = "denied"
    EXPIRED = "expired"
    CANCELLED = "cancelled"


class AuthorizationStatus(StrEnum):
    ACTIVE = "active"
    CONSUMED = "consumed"
    REVOKED = "revoked"
    EXPIRED = "expired"


def _utc_now() -> datetime:
    return datetime.now(
        timezone.utc
    )


def _format_datetime(
    value: datetime | None,
) -> str | None:
    if value is None:
        return None

    return value.astimezone(
        timezone.utc
    ).isoformat(
        timespec="seconds"
    )


def _parse_datetime(
    value: str,
    *,
    field_name: str,
) -> datetime:
    try:
        parsed = datetime.fromisoformat(
            value
        )

    except ValueError as error:
        raise PermissionValidationError(
            f"O campo '{field_name}' contém uma data inválida."
        ) from error

    if parsed.tzinfo is None:
        parsed = parsed.replace(
            tzinfo=timezone.utc
        )

    return parsed.astimezone(
        timezone.utc
    )


def _clean_text(
    value: Any,
    *,
    field_name: str,
    required: bool = True,
) -> str:
    if value is None:
        if required:
            raise PermissionValidationError(
                f"O campo '{field_name}' é obrigatório."
            )

        return ""

    text = str(
        value
    ).strip()

    if required and not text:
        raise PermissionValidationError(
            f"O campo '{field_name}' não pode estar vazio."
        )

    return text


def _json_safe_object(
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
        raise PermissionValidationError(
            f"O campo '{field_name}' deve ser um objeto."
        )

    try:
        encoded = json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            default=str,
        )
        decoded = json.loads(
            encoded
        )

    except (
        TypeError,
        ValueError,
        json.JSONDecodeError,
    ) as error:
        raise PermissionValidationError(
            f"O campo '{field_name}' não pode ser serializado em JSON."
        ) from error

    if not isinstance(
        decoded,
        dict,
    ):
        raise PermissionValidationError(
            f"O campo '{field_name}' deve ser um objeto."
        )

    return decoded


def _canonical_json(
    value: Any,
) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )


@dataclass(frozen=True, slots=True)
class PermissionPolicy:
    """
    Política padrão do Alfred.

    LOW pode ser permitido automaticamente.
    MEDIUM normalmente exige confirmação.
    HIGH e CRITICAL sempre exigem confirmação.
    Ações bloqueadas permanecem negadas independentemente do risco informado.
    """

    auto_allow_low_risk: bool = True
    confirm_medium_risk: bool = True
    default_authorization_ttl_seconds: int = 300
    maximum_authorization_ttl_seconds: int = 3600
    blocked_actions: frozenset[str] = frozenset()
    always_confirm_actions: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        if self.default_authorization_ttl_seconds < 1:
            raise PermissionValidationError(
                "O TTL padrão deve ser maior ou igual a 1 segundo."
            )

        if (
            self.maximum_authorization_ttl_seconds
            < self.default_authorization_ttl_seconds
        ):
            raise PermissionValidationError(
                "O TTL máximo não pode ser menor que o TTL padrão."
            )

        blocked_actions = frozenset(
            _clean_text(
                action,
                field_name="blocked_action",
            )
            for action in self.blocked_actions
        )

        always_confirm_actions = frozenset(
            _clean_text(
                action,
                field_name="always_confirm_action",
            )
            for action in self.always_confirm_actions
        )

        object.__setattr__(
            self,
            "blocked_actions",
            blocked_actions,
        )
        object.__setattr__(
            self,
            "always_confirm_actions",
            always_confirm_actions,
        )


@dataclass(frozen=True, slots=True)
class PermissionSubject:
    action: str
    arguments: dict[str, Any]
    agent: str
    risk_level: RiskLevel
    plan_id: str | None = None
    step_id: str | None = None
    metadata: dict[str, Any] = field(
        default_factory=dict
    )

    def __post_init__(self) -> None:
        action = _clean_text(
            self.action,
            field_name="action",
        )
        agent = _clean_text(
            self.agent,
            field_name="agent",
        )

        try:
            risk_level = RiskLevel(
                self.risk_level
            )

        except ValueError as error:
            raise PermissionValidationError(
                "O nível de risco informado é inválido."
            ) from error

        arguments = _json_safe_object(
            self.arguments,
            field_name="arguments",
        )
        metadata = _json_safe_object(
            self.metadata,
            field_name="metadata",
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

        object.__setattr__(
            self,
            "action",
            action,
        )
        object.__setattr__(
            self,
            "agent",
            agent,
        )
        object.__setattr__(
            self,
            "risk_level",
            risk_level,
        )
        object.__setattr__(
            self,
            "arguments",
            arguments,
        )
        object.__setattr__(
            self,
            "metadata",
            metadata,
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

    def binding_data(
        self,
    ) -> dict[str, Any]:
        """
        Dados exatos ligados à autorização.

        metadata não entra no vínculo porque pode receber informações de
        auditoria sem alterar a ação autorizada.
        """

        return {
            "action": self.action,
            "arguments": self.arguments,
            "agent": self.agent,
            "risk_level": self.risk_level.value,
            "plan_id": self.plan_id,
            "step_id": self.step_id,
        }

    def fingerprint(
        self,
    ) -> str:
        return hashlib.sha256(
            _canonical_json(
                self.binding_data()
            ).encode(
                "utf-8"
            )
        ).hexdigest()

    def to_dict(
        self,
        *,
        redact_keys: Iterable[str] = (),
    ) -> dict[str, Any]:
        redacted = {
            str(key)
            for key in redact_keys
        }

        arguments = {
            key: (
                "[REDACTED]"
                if key in redacted
                else value
            )
            for key, value in self.arguments.items()
        }

        return {
            "action": self.action,
            "arguments": arguments,
            "agent": self.agent,
            "risk_level": self.risk_level.value,
            "plan_id": self.plan_id,
            "step_id": self.step_id,
            "metadata": self.metadata,
            "fingerprint": self.fingerprint(),
        }


@dataclass(frozen=True, slots=True)
class PermissionEvaluation:
    decision: PermissionDecision
    reason: str
    subject: PermissionSubject

    @property
    def allowed_without_confirmation(
        self,
    ) -> bool:
        return self.decision == PermissionDecision.ALLOW

    @property
    def confirmation_required(
        self,
    ) -> bool:
        return (
            self.decision
            == PermissionDecision.REQUIRE_CONFIRMATION
        )

    @property
    def denied(
        self,
    ) -> bool:
        return self.decision == PermissionDecision.DENY


@dataclass(slots=True)
class PermissionRequest:
    request_id: str
    subject: PermissionSubject
    reason: str
    status: PermissionRequestStatus = PermissionRequestStatus.PENDING
    created_at: datetime = field(
        default_factory=_utc_now
    )
    expires_at: datetime | None = None
    decided_at: datetime | None = None
    decision_reason: str | None = None
    authorization_id: str | None = None

    def __post_init__(self) -> None:
        self.request_id = _clean_text(
            self.request_id,
            field_name="request_id",
        )
        self.reason = _clean_text(
            self.reason,
            field_name="reason",
        )

        try:
            self.status = PermissionRequestStatus(
                self.status
            )

        except ValueError as error:
            raise PermissionValidationError(
                "Status de solicitação de permissão inválido."
            ) from error

        if (
            self.expires_at is not None
            and self.expires_at <= self.created_at
        ):
            raise PermissionValidationError(
                "expires_at deve ser posterior a created_at."
            )

    def refresh_expiration(
        self,
        now: datetime | None = None,
    ) -> None:
        now = now or _utc_now()

        if (
            self.status == PermissionRequestStatus.PENDING
            and self.expires_at is not None
            and now >= self.expires_at
        ):
            self.status = PermissionRequestStatus.EXPIRED
            self.decided_at = now
            self.decision_reason = (
                "A solicitação expirou sem resposta do usuário."
            )

    def to_dict(
        self,
        *,
        redact_keys: Iterable[str] = (),
    ) -> dict[str, Any]:
        self.refresh_expiration()

        return {
            "request_id": self.request_id,
            "subject": self.subject.to_dict(
                redact_keys=redact_keys
            ),
            "reason": self.reason,
            "status": self.status.value,
            "created_at": _format_datetime(
                self.created_at
            ),
            "expires_at": _format_datetime(
                self.expires_at
            ),
            "decided_at": _format_datetime(
                self.decided_at
            ),
            "decision_reason": self.decision_reason,
            "authorization_id": self.authorization_id,
        }


@dataclass(slots=True)
class AuthorizationToken:
    authorization_id: str
    request_id: str
    subject_fingerprint: str
    signature: str
    issued_at: datetime
    expires_at: datetime
    approved_by: str
    max_uses: int = 1
    uses: int = 0
    status: AuthorizationStatus = AuthorizationStatus.ACTIVE
    metadata: dict[str, Any] = field(
        default_factory=dict
    )

    def __post_init__(self) -> None:
        self.authorization_id = _clean_text(
            self.authorization_id,
            field_name="authorization_id",
        )
        self.request_id = _clean_text(
            self.request_id,
            field_name="request_id",
        )
        self.subject_fingerprint = _clean_text(
            self.subject_fingerprint,
            field_name="subject_fingerprint",
        )
        self.signature = _clean_text(
            self.signature,
            field_name="signature",
        )
        self.approved_by = _clean_text(
            self.approved_by,
            field_name="approved_by",
        )

        try:
            self.status = AuthorizationStatus(
                self.status
            )

        except ValueError as error:
            raise PermissionValidationError(
                "Status de autorização inválido."
            ) from error

        if self.expires_at <= self.issued_at:
            raise PermissionValidationError(
                "A autorização precisa expirar após sua emissão."
            )

        if self.max_uses < 1:
            raise PermissionValidationError(
                "max_uses deve ser maior ou igual a 1."
            )

        if self.uses < 0 or self.uses > self.max_uses:
            raise PermissionValidationError(
                "O número de usos da autorização é inválido."
            )

        self.metadata = _json_safe_object(
            self.metadata,
            field_name="metadata",
        )

    @property
    def remaining_uses(
        self,
    ) -> int:
        return max(
            0,
            self.max_uses - self.uses,
        )

    def refresh_status(
        self,
        now: datetime | None = None,
    ) -> None:
        now = now or _utc_now()

        if (
            self.status == AuthorizationStatus.ACTIVE
            and now >= self.expires_at
        ):
            self.status = AuthorizationStatus.EXPIRED

        if (
            self.status == AuthorizationStatus.ACTIVE
            and self.uses >= self.max_uses
        ):
            self.status = AuthorizationStatus.CONSUMED

    def to_dict(
        self,
    ) -> dict[str, Any]:
        self.refresh_status()

        return {
            "authorization_id": self.authorization_id,
            "request_id": self.request_id,
            "subject_fingerprint": self.subject_fingerprint,
            "issued_at": _format_datetime(
                self.issued_at
            ),
            "expires_at": _format_datetime(
                self.expires_at
            ),
            "approved_by": self.approved_by,
            "max_uses": self.max_uses,
            "uses": self.uses,
            "remaining_uses": self.remaining_uses,
            "status": self.status.value,
            "metadata": self.metadata,
        }


class PermissionManager:
    """
    Controle central de risco, confirmação e autorização.

    As autorizações são vinculadas ao hash canônico da ação, argumentos,
    agente, plano e etapa. Alterar qualquer um desses dados invalida o uso.
    Tokens são mantidos apenas em memória neste módulo; a persistência do
    estado de tarefas será tratada pelo TaskStore.
    """

    def __init__(
        self,
        policy: PermissionPolicy | None = None,
        *,
        secret_key: bytes | None = None,
    ) -> None:
        self.policy = (
            policy
            if policy is not None
            else PermissionPolicy()
        )

        self._secret_key = (
            bytes(
                secret_key
            )
            if secret_key is not None
            else secrets.token_bytes(
                32
            )
        )

        if len(
            self._secret_key
        ) < 16:
            raise PermissionValidationError(
                "A chave interna de autorização é muito curta."
            )

        self._requests: dict[
            str,
            PermissionRequest,
        ] = {}
        self._authorizations: dict[
            str,
            AuthorizationToken,
        ] = {}

    def evaluate(
        self,
        subject: PermissionSubject,
        *,
        tool_requires_confirmation: bool = False,
    ) -> PermissionEvaluation:
        if not isinstance(
            subject,
            PermissionSubject,
        ):
            raise PermissionValidationError(
                "subject deve ser uma instância de PermissionSubject."
            )

        if subject.action in self.policy.blocked_actions:
            return PermissionEvaluation(
                decision=PermissionDecision.DENY,
                reason=(
                    f"A ação '{subject.action}' está bloqueada "
                    "pela política central."
                ),
                subject=subject,
            )

        if (
            subject.action
            in self.policy.always_confirm_actions
        ):
            return PermissionEvaluation(
                decision=PermissionDecision.REQUIRE_CONFIRMATION,
                reason=(
                    f"A ação '{subject.action}' sempre exige "
                    "confirmação do usuário."
                ),
                subject=subject,
            )

        if tool_requires_confirmation:
            return PermissionEvaluation(
                decision=PermissionDecision.REQUIRE_CONFIRMATION,
                reason=(
                    "A ferramenta associada exige confirmação "
                    "antes da execução."
                ),
                subject=subject,
            )

        if subject.risk_level in {
            RiskLevel.HIGH,
            RiskLevel.CRITICAL,
        }:
            return PermissionEvaluation(
                decision=PermissionDecision.REQUIRE_CONFIRMATION,
                reason=(
                    f"A ação possui risco {subject.risk_level.value}."
                ),
                subject=subject,
            )

        if (
            subject.risk_level == RiskLevel.MEDIUM
            and self.policy.confirm_medium_risk
        ):
            return PermissionEvaluation(
                decision=PermissionDecision.REQUIRE_CONFIRMATION,
                reason=(
                    "A política exige confirmação para ações "
                    "de risco médio."
                ),
                subject=subject,
            )

        if (
            subject.risk_level == RiskLevel.LOW
            and self.policy.auto_allow_low_risk
        ):
            return PermissionEvaluation(
                decision=PermissionDecision.ALLOW,
                reason=(
                    "A ação de baixo risco pode ser executada "
                    "sem confirmação."
                ),
                subject=subject,
            )

        return PermissionEvaluation(
            decision=PermissionDecision.REQUIRE_CONFIRMATION,
            reason=(
                "A política não permite autorização automática "
                "para esta ação."
            ),
            subject=subject,
        )

    def create_request(
        self,
        subject: PermissionSubject,
        *,
        reason: str,
        request_ttl_seconds: int = 900,
    ) -> PermissionRequest:
        if request_ttl_seconds < 1:
            raise PermissionValidationError(
                "request_ttl_seconds deve ser maior ou igual a 1."
            )

        evaluation = self.evaluate(
            subject
        )

        if evaluation.denied:
            raise PermissionDeniedError(
                evaluation.reason
            )

        if evaluation.allowed_without_confirmation:
            raise PermissionValidationError(
                "Esta ação não precisa de uma solicitação de confirmação."
            )

        now = _utc_now()

        request = PermissionRequest(
            request_id=uuid.uuid4().hex,
            subject=subject,
            reason=reason,
            status=PermissionRequestStatus.PENDING,
            created_at=now,
            expires_at=now
            + timedelta(
                seconds=request_ttl_seconds
            ),
        )

        self._requests[
            request.request_id
        ] = request

        return request

    def get_request(
        self,
        request_id: str,
    ) -> PermissionRequest:
        request_id = _clean_text(
            request_id,
            field_name="request_id",
        )

        try:
            request = self._requests[
                request_id
            ]

        except KeyError as error:
            raise PermissionValidationError(
                f"A solicitação '{request_id}' não existe."
            ) from error

        request.refresh_expiration()

        return request

    def approve(
        self,
        request_id: str,
        *,
        approved_by: str = "user",
        ttl_seconds: int | None = None,
        max_uses: int = 1,
        metadata: Mapping[str, Any] | None = None,
    ) -> AuthorizationToken:
        request = self.get_request(
            request_id
        )

        if (
            request.status
            != PermissionRequestStatus.PENDING
        ):
            raise PermissionValidationError(
                "Somente solicitações pendentes podem ser aprovadas."
            )

        ttl = (
            self.policy.default_authorization_ttl_seconds
            if ttl_seconds is None
            else int(
                ttl_seconds
            )
        )

        if ttl < 1:
            raise PermissionValidationError(
                "ttl_seconds deve ser maior ou igual a 1."
            )

        if ttl > self.policy.maximum_authorization_ttl_seconds:
            raise PermissionValidationError(
                "ttl_seconds ultrapassa o limite da política."
            )

        if max_uses < 1:
            raise PermissionValidationError(
                "max_uses deve ser maior ou igual a 1."
            )

        now = _utc_now()
        authorization_id = uuid.uuid4().hex
        subject_fingerprint = request.subject.fingerprint()
        expires_at = now + timedelta(
            seconds=ttl
        )

        signature = self._create_signature(
            authorization_id=authorization_id,
            request_id=request.request_id,
            subject_fingerprint=subject_fingerprint,
            expires_at=expires_at,
            max_uses=max_uses,
        )

        token = AuthorizationToken(
            authorization_id=authorization_id,
            request_id=request.request_id,
            subject_fingerprint=subject_fingerprint,
            signature=signature,
            issued_at=now,
            expires_at=expires_at,
            approved_by=approved_by,
            max_uses=max_uses,
            metadata=_json_safe_object(
                metadata,
                field_name="metadata",
            ),
        )

        self._authorizations[
            authorization_id
        ] = token

        request.status = PermissionRequestStatus.APPROVED
        request.decided_at = now
        request.decision_reason = (
            f"Autorizado por {token.approved_by}."
        )
        request.authorization_id = authorization_id

        return token

    def deny(
        self,
        request_id: str,
        *,
        reason: str = "Ação não autorizada pelo usuário.",
    ) -> PermissionRequest:
        request = self.get_request(
            request_id
        )

        if (
            request.status
            != PermissionRequestStatus.PENDING
        ):
            raise PermissionValidationError(
                "Somente solicitações pendentes podem ser negadas."
            )

        request.status = PermissionRequestStatus.DENIED
        request.decided_at = _utc_now()
        request.decision_reason = _clean_text(
            reason,
            field_name="reason",
        )

        return request

    def cancel_request(
        self,
        request_id: str,
        *,
        reason: str = "Solicitação cancelada.",
    ) -> PermissionRequest:
        request = self.get_request(
            request_id
        )

        if (
            request.status
            != PermissionRequestStatus.PENDING
        ):
            raise PermissionValidationError(
                "Somente solicitações pendentes podem ser canceladas."
            )

        request.status = PermissionRequestStatus.CANCELLED
        request.decided_at = _utc_now()
        request.decision_reason = _clean_text(
            reason,
            field_name="reason",
        )

        return request

    def get_authorization(
        self,
        authorization_id: str,
    ) -> AuthorizationToken:
        authorization_id = _clean_text(
            authorization_id,
            field_name="authorization_id",
        )

        try:
            token = self._authorizations[
                authorization_id
            ]

        except KeyError as error:
            raise PermissionDeniedError(
                "A autorização informada não existe."
            ) from error

        token.refresh_status()

        return token

    def validate_authorization(
        self,
        authorization_id: str,
        subject: PermissionSubject,
    ) -> AuthorizationToken:
        token = self.get_authorization(
            authorization_id
        )

        if token.status == AuthorizationStatus.EXPIRED:
            raise AuthorizationExpiredError(
                "A autorização expirou."
            )

        if token.status == AuthorizationStatus.REVOKED:
            raise PermissionDeniedError(
                "A autorização foi revogada."
            )

        if token.status == AuthorizationStatus.CONSUMED:
            raise PermissionDeniedError(
                "A autorização já foi consumida."
            )

        expected_fingerprint = subject.fingerprint()

        if not hmac.compare_digest(
            token.subject_fingerprint,
            expected_fingerprint,
        ):
            raise AuthorizationMismatchError(
                "A autorização não corresponde exatamente "
                "à ação, aos argumentos, ao agente e à etapa."
            )

        expected_signature = self._create_signature(
            authorization_id=token.authorization_id,
            request_id=token.request_id,
            subject_fingerprint=token.subject_fingerprint,
            expires_at=token.expires_at,
            max_uses=token.max_uses,
        )

        if not hmac.compare_digest(
            token.signature,
            expected_signature,
        ):
            raise PermissionDeniedError(
                "A assinatura interna da autorização é inválida."
            )

        return token

    def consume_authorization(
        self,
        authorization_id: str,
        subject: PermissionSubject,
    ) -> AuthorizationToken:
        token = self.validate_authorization(
            authorization_id,
            subject,
        )

        token.uses += 1
        token.refresh_status()

        return token

    def revoke_authorization(
        self,
        authorization_id: str,
        *,
        reason: str = "Autorização revogada.",
    ) -> AuthorizationToken:
        token = self.get_authorization(
            authorization_id
        )

        if token.status in {
            AuthorizationStatus.CONSUMED,
            AuthorizationStatus.EXPIRED,
        }:
            raise PermissionValidationError(
                "Uma autorização encerrada não pode ser revogada."
            )

        token.status = AuthorizationStatus.REVOKED
        token.metadata[
            "revocation_reason"
        ] = _clean_text(
            reason,
            field_name="reason",
        )
        token.metadata[
            "revoked_at"
        ] = _format_datetime(
            _utc_now()
        )

        return token

    def cleanup_expired(
        self,
    ) -> tuple[int, int]:
        expired_requests = 0
        expired_authorizations = 0
        now = _utc_now()

        for request in self._requests.values():
            previous_status = request.status
            request.refresh_expiration(
                now
            )

            if (
                previous_status
                != PermissionRequestStatus.EXPIRED
                and request.status
                == PermissionRequestStatus.EXPIRED
            ):
                expired_requests += 1

        for token in self._authorizations.values():
            previous_status = token.status
            token.refresh_status(
                now
            )

            if (
                previous_status
                != AuthorizationStatus.EXPIRED
                and token.status
                == AuthorizationStatus.EXPIRED
            ):
                expired_authorizations += 1

        return (
            expired_requests,
            expired_authorizations,
        )

    def pending_requests(
        self,
    ) -> tuple[PermissionRequest, ...]:
        self.cleanup_expired()

        requests = [
            request
            for request in self._requests.values()
            if (
                request.status
                == PermissionRequestStatus.PENDING
            )
        ]

        requests.sort(
            key=lambda request: request.created_at
        )

        return tuple(
            requests
        )

    def active_authorizations(
        self,
    ) -> tuple[AuthorizationToken, ...]:
        self.cleanup_expired()

        authorizations = [
            token
            for token in self._authorizations.values()
            if token.status == AuthorizationStatus.ACTIVE
        ]

        authorizations.sort(
            key=lambda token: token.issued_at
        )

        return tuple(
            authorizations
        )

    def status_report(
        self,
    ) -> str:
        self.cleanup_expired()

        request_counts = {
            status.value: 0
            for status in PermissionRequestStatus
        }
        authorization_counts = {
            status.value: 0
            for status in AuthorizationStatus
        }

        for request in self._requests.values():
            request_counts[
                request.status.value
            ] += 1

        for token in self._authorizations.values():
            authorization_counts[
                token.status.value
            ] += 1

        return (
            "Controle de permissões\n"
            f"Solicitações: {request_counts}\n"
            f"Autorizações: {authorization_counts}\n"
            f"TTL padrão: "
            f"{self.policy.default_authorization_ttl_seconds}s\n"
            f"TTL máximo: "
            f"{self.policy.maximum_authorization_ttl_seconds}s"
        )

    def _create_signature(
        self,
        *,
        authorization_id: str,
        request_id: str,
        subject_fingerprint: str,
        expires_at: datetime,
        max_uses: int,
    ) -> str:
        payload = {
            "authorization_id": authorization_id,
            "request_id": request_id,
            "subject_fingerprint": subject_fingerprint,
            "expires_at": _format_datetime(
                expires_at
            ),
            "max_uses": max_uses,
        }

        return hmac.new(
            self._secret_key,
            _canonical_json(
                payload
            ).encode(
                "utf-8"
            ),
            hashlib.sha256,
        ).hexdigest()