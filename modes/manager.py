from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Any

from modes.connectivity import (
    ConnectivityConfig,
    InternetMonitor,
)
from modes.models import (
    EffectiveMode,
    InternetCheckResult,
    InternetState,
    ModeDecision,
    ModePreference,
    ModeStatus,
    OnlineAction,
    OnlineUseDecision,
    PrivacyContext,
)
from modes.privacy import (
    PrivacyPolicy,
    PrivacyPolicyConfig,
)


class OperationModeError(RuntimeError):
    """Erro ao decidir ou atualizar o modo de operação."""


@dataclass(frozen=True, slots=True)
class OperationModeConfig:
    preference: ModePreference = ModePreference.AUTO
    automatic_detection: bool = True
    start_monitor_automatically: bool = True
    local_llm_preferred: bool = True
    remote_llm_enabled: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "preference",
            ModePreference(self.preference),
        )


class OperationModeManager:
    """
    Centraliza conectividade, alternância de modo e privacidade.

    Estar online não significa enviar dados: cada ação passa pela política.
    O LLM permanece local por padrão.
    """

    def __init__(
        self,
        *,
        config: OperationModeConfig | None = None,
        connectivity_config: ConnectivityConfig | None = None,
        privacy_config: PrivacyPolicyConfig | None = None,
        monitor: InternetMonitor | None = None,
        privacy_policy: PrivacyPolicy | None = None,
    ) -> None:
        self.config = config or OperationModeConfig()
        self.monitor = monitor or InternetMonitor(
            connectivity_config
        )
        self.privacy_policy = privacy_policy or PrivacyPolicy(
            privacy_config
        )
        self._lock = threading.RLock()
        self._preference = self.config.preference
        self._core_runtimes: list[Any] = []
        self.monitor.subscribe(
            self._on_connectivity_changed
        )

        self.monitor.check(force=True)

        if (
            self.config.automatic_detection
            and self.config.start_monitor_automatically
        ):
            self.monitor.start()

    @property
    def preference(self) -> ModePreference:
        with self._lock:
            return self._preference

    def set_preference(
        self,
        preference: ModePreference | str,
    ) -> ModeStatus:
        normalized = ModePreference(preference)

        with self._lock:
            self._preference = normalized

        self.refresh(force=True)
        return self.status(force_check=False)

    def _effective_mode(
        self,
        internet: InternetCheckResult,
    ) -> EffectiveMode:
        preference = self.preference

        if preference == ModePreference.OFFLINE:
            return EffectiveMode.OFFLINE

        if internet.state != InternetState.ONLINE:
            return EffectiveMode.OFFLINE

        return EffectiveMode.ONLINE

    def refresh(
        self,
        *,
        force: bool = True,
    ) -> InternetCheckResult:
        internet = self.monitor.check(force=force)
        self._sync_core_runtimes(internet)
        return internet

    def _on_connectivity_changed(
        self,
        result: InternetCheckResult,
    ) -> None:
        self._sync_core_runtimes(result)

    def attach_core_runtime(
        self,
        runtime: Any,
    ) -> None:
        if runtime is None or not hasattr(runtime, "executor"):
            raise OperationModeError(
                "O runtime informado não possui executor."
            )

        with self._lock:
            if runtime not in self._core_runtimes:
                self._core_runtimes.append(runtime)

        self._sync_core_runtimes(
            self.monitor.snapshot()
        )

    def detach_core_runtime(
        self,
        runtime: Any,
    ) -> None:
        with self._lock:
            if runtime in self._core_runtimes:
                self._core_runtimes.remove(runtime)

    def _sync_core_runtimes(
        self,
        internet: InternetCheckResult,
    ) -> None:
        online_available = (
            self._effective_mode(internet)
            == EffectiveMode.ONLINE
        )

        with self._lock:
            runtimes = tuple(self._core_runtimes)

        for runtime in runtimes:
            try:
                runtime.executor.online_available = online_available
            except Exception:
                continue

    def status(
        self,
        *,
        force_check: bool = False,
    ) -> ModeStatus:
        internet = self.monitor.check(
            force=force_check
        )
        effective_mode = self._effective_mode(internet)

        return ModeStatus(
            preference=self.preference,
            effective_mode=effective_mode,
            internet=internet,
            automatic_detection=(
                self.config.automatic_detection
            ),
            monitor_running=self.monitor.running,
            local_llm_preferred=(
                self.config.local_llm_preferred
            ),
            remote_llm_enabled=(
                self.config.remote_llm_enabled
                and self.privacy_policy.config.allow_remote_llm
            ),
            online_tools_available=(
                effective_mode == EffectiveMode.ONLINE
            ),
        )

    def decide(
        self,
        text: str,
        *,
        action: OnlineAction | str,
        context: PrivacyContext | None = None,
        preference: ModePreference | str | None = None,
        force_connectivity_check: bool = False,
    ) -> ModeDecision:
        requested_action = OnlineAction(action)
        effective_preference = (
            ModePreference(preference)
            if preference is not None
            else self.preference
        )
        internet = self.monitor.check(
            force=force_connectivity_check
        )
        privacy = self.privacy_policy.evaluate(
            text,
            action=requested_action,
            context=context,
        )

        reasons: list[str] = []

        if effective_preference == ModePreference.OFFLINE:
            reasons.append(
                "O modo offline foi selecionado."
            )
            return ModeDecision(
                preference=effective_preference,
                effective_mode=EffectiveMode.OFFLINE,
                internet=internet,
                privacy=privacy,
                online_allowed=False,
                local_only=True,
                provider_scope="local_only",
                reasons=tuple(reasons),
            )

        if internet.state != InternetState.ONLINE:
            reasons.append(
                "A internet não está disponível."
            )
            return ModeDecision(
                preference=effective_preference,
                effective_mode=EffectiveMode.OFFLINE,
                internet=internet,
                privacy=privacy,
                online_allowed=False,
                local_only=True,
                provider_scope="local_only",
                reasons=tuple(reasons),
            )

        if privacy.decision == OnlineUseDecision.BLOCK_ONLINE:
            reasons.extend(privacy.reasons)
            return ModeDecision(
                preference=effective_preference,
                effective_mode=EffectiveMode.ONLINE,
                internet=internet,
                privacy=privacy,
                online_allowed=False,
                local_only=True,
                provider_scope="local_only",
                reasons=tuple(reasons),
            )

        if privacy.decision == OnlineUseDecision.REQUIRE_CONFIRMATION:
            reasons.extend(privacy.reasons)
            return ModeDecision(
                preference=effective_preference,
                effective_mode=EffectiveMode.ONLINE,
                internet=internet,
                privacy=privacy,
                online_allowed=False,
                local_only=True,
                provider_scope="local_only",
                reasons=tuple(reasons),
            )

        if privacy.decision == OnlineUseDecision.LOCAL_ONLY:
            reasons.extend(privacy.reasons)
            return ModeDecision(
                preference=effective_preference,
                effective_mode=EffectiveMode.ONLINE,
                internet=internet,
                privacy=privacy,
                online_allowed=False,
                local_only=True,
                provider_scope="local_only",
                reasons=tuple(reasons),
            )

        remote_llm_action = (
            requested_action == OnlineAction.REMOTE_LLM
        )
        remote_llm_allowed = (
            remote_llm_action
            and self.config.remote_llm_enabled
            and self.privacy_policy.config.allow_remote_llm
        )

        if remote_llm_action and not remote_llm_allowed:
            reasons.append(
                "O LLM remoto está desabilitado; o modelo local será usado."
            )
            provider_scope = "local_only"
            local_only = True
            online_allowed = False
        else:
            reasons.extend(privacy.reasons)
            provider_scope = (
                "local_or_remote"
                if remote_llm_allowed
                else "online_tool"
            )
            local_only = False
            online_allowed = True

        return ModeDecision(
            preference=effective_preference,
            effective_mode=EffectiveMode.ONLINE,
            internet=internet,
            privacy=privacy,
            online_allowed=online_allowed,
            local_only=local_only,
            provider_scope=provider_scope,
            reasons=tuple(reasons),
        )

    def start(self) -> None:
        if self.config.automatic_detection:
            self.monitor.start()

    def stop(self) -> None:
        self.monitor.stop()

    def close(self) -> None:
        self.monitor.unsubscribe(
            self._on_connectivity_changed
        )
        self.monitor.close()

    def __enter__(self) -> OperationModeManager:
        self.start()
        return self

    def __exit__(
        self,
        exc_type: object,
        exc_value: object,
        traceback: object,
    ) -> None:
        self.close()
