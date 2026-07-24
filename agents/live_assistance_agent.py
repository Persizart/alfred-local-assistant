from __future__ import annotations

import json
import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Protocol, Sequence


class LiveAssistanceAgentError(RuntimeError):
    """Erro ao conduzir uma sessão de assistência ao vivo."""


class LiveAssistanceLLM(Protocol):
    def chat(self, messages: Sequence[dict[str, str]]) -> str:
        """Gera uma resposta no formato de chat."""


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass(frozen=True, slots=True)
class AssistanceEvent:
    event_id: str
    event_type: str
    content: str
    created_at: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def format_report(self) -> str:
        metadata = (
            json.dumps(self.metadata, ensure_ascii=False, default=str)
            if self.metadata
            else "{}"
        )
        return (
            f"[{self.created_at}] {self.event_type}: {self.content}\n"
            f"Metadados: {metadata}"
        )


@dataclass(frozen=True, slots=True)
class AssistanceSessionSnapshot:
    session_id: str
    title: str
    objective: str
    status: str
    started_at: str
    updated_at: str
    current_step: str | None
    blockers: tuple[str, ...]
    notes: tuple[str, ...]
    event_count: int

    def format_report(self) -> str:
        blockers = "\n".join(f"- {item}" for item in self.blockers) or "(nenhum)"
        notes = "\n".join(f"- {item}" for item in self.notes) or "(nenhuma)"
        return (
            f"Sessão: {self.session_id}\n"
            f"Título: {self.title}\n"
            f"Objetivo: {self.objective}\n"
            f"Status: {self.status}\n"
            f"Iniciada em: {self.started_at}\n"
            f"Atualizada em: {self.updated_at}\n"
            f"Etapa atual: {self.current_step or '(não definida)'}\n"
            f"Eventos: {self.event_count}\n\n"
            f"Bloqueios:\n{blockers}\n\n"
            f"Notas:\n{notes}"
        )


@dataclass(frozen=True, slots=True)
class AssistanceReply:
    session_id: str
    reply: str
    suggested_next_step: str | None
    detected_blockers: tuple[str, ...]
    session_status: str

    def format_report(self) -> str:
        blockers = (
            "\n".join(f"- {item}" for item in self.detected_blockers)
            or "(nenhum)"
        )
        return (
            f"Sessão: {self.session_id}\n"
            f"Status: {self.session_status}\n\n"
            f"Resposta:\n{self.reply}\n\n"
            f"Próximo passo:\n{self.suggested_next_step or '(nenhum)'}\n\n"
            f"Bloqueios detectados:\n{blockers}"
        )


@dataclass(slots=True)
class _Session:
    session_id: str
    title: str
    objective: str
    status: str
    started_at: str
    updated_at: str
    current_step: str | None = None
    blockers: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    events: list[AssistanceEvent] = field(default_factory=list)


class LiveAssistanceAgent:
    """
    Acompanha uma tarefa em tempo real sem executar ações diretamente.

    O agente registra o progresso, detecta bloqueios, sugere um único próximo
    passo e gera um resumo final. Ações reais continuam sob responsabilidade
    do Orchestrator, das ferramentas e do sistema de autorizações.
    """

    ACTIVE = "active"
    PAUSED = "paused"
    COMPLETED = "completed"
    CANCELLED = "cancelled"

    _TERMINAL = {COMPLETED, CANCELLED}

    _SYSTEM_PROMPT = """
Você é o agente de assistência ao vivo do Alfred.
Acompanhe o usuário durante uma tarefa e responda em português do Brasil.

Regras:
- use somente o contexto fornecido;
- não invente resultados nem afirme que algo foi executado;
- não peça senhas, tokens ou segredos;
- quando uma ação real for necessária, informe que ela depende do Orchestrator
  e das autorizações do Alfred;
- identifique bloqueios reais;
- sugira apenas um próximo passo;
- responda somente com JSON válido, sem Markdown.

Formato obrigatório:
{
  "reply": "resposta objetiva",
  "suggested_next_step": "um próximo passo ou null",
  "detected_blockers": ["bloqueio"],
  "session_status": "active"
}

session_status deve ser active, paused ou completed.
""".strip()

    def __init__(
        self,
        llm: LiveAssistanceLLM,
        *,
        max_events_per_session: int = 100,
        max_context_characters: int = 12_000,
    ) -> None:
        if max_events_per_session <= 0:
            raise ValueError("max_events_per_session deve ser maior que zero.")
        if max_context_characters <= 0:
            raise ValueError("max_context_characters deve ser maior que zero.")

        self.llm = llm
        self.max_events_per_session = max_events_per_session
        self.max_context_characters = max_context_characters
        self._sessions: dict[str, _Session] = {}
        self._lock = threading.RLock()

    def status(self) -> str:
        with self._lock:
            active = sum(1 for item in self._sessions.values() if item.status == self.ACTIVE)
            paused = sum(1 for item in self._sessions.values() if item.status == self.PAUSED)
        return (
            "Agente de assistência ao vivo disponível.\n"
            "Capacidades:\n"
            "- iniciar e acompanhar sessões;\n"
            "- registrar atualizações e notas;\n"
            "- identificar e resolver bloqueios;\n"
            "- sugerir um único próximo passo;\n"
            "- pausar, retomar, concluir e cancelar;\n"
            "- gerar resumo final.\n\n"
            f"Sessões ativas: {active}\n"
            f"Sessões pausadas: {paused}"
        )

    @staticmethod
    def _clean(value: str, field_name: str, maximum: int = 8_000) -> str:
        text = str(value).strip()
        if not text:
            raise LiveAssistanceAgentError(f"O campo '{field_name}' não pode estar vazio.")
        if "\x00" in text:
            raise LiveAssistanceAgentError(f"O campo '{field_name}' contém caractere inválido.")
        if len(text) > maximum:
            raise LiveAssistanceAgentError(
                f"O campo '{field_name}' excede {maximum} caracteres."
            )
        return text

    @classmethod
    def _optional(cls, value: str | None, field_name: str, maximum: int = 8_000) -> str | None:
        if value is None:
            return None
        return cls._clean(value, field_name, maximum)

    def _get(self, session_id: str) -> _Session:
        session_id = self._clean(session_id, "session_id", 128)
        session = self._sessions.get(session_id)
        if session is None:
            raise LiveAssistanceAgentError("A sessão não foi encontrada.")
        return session

    @staticmethod
    def _snapshot(session: _Session) -> AssistanceSessionSnapshot:
        return AssistanceSessionSnapshot(
            session_id=session.session_id,
            title=session.title,
            objective=session.objective,
            status=session.status,
            started_at=session.started_at,
            updated_at=session.updated_at,
            current_step=session.current_step,
            blockers=tuple(session.blockers),
            notes=tuple(session.notes),
            event_count=len(session.events),
        )

    def _event(
        self,
        session: _Session,
        event_type: str,
        content: str,
        metadata: dict[str, Any] | None = None,
    ) -> AssistanceEvent:
        event = AssistanceEvent(
            event_id=uuid.uuid4().hex,
            event_type=self._clean(event_type, "event_type", 80),
            content=self._clean(content, "content"),
            created_at=_now_iso(),
            metadata=dict(metadata or {}),
        )
        session.events.append(event)
        if len(session.events) > self.max_events_per_session:
            del session.events[: len(session.events) - self.max_events_per_session]
        session.updated_at = event.created_at
        return event

    def start_session(
        self,
        objective: str,
        *,
        title: str | None = None,
        initial_context: str | None = None,
    ) -> AssistanceSessionSnapshot:
        objective = self._clean(objective, "objective")
        title = self._optional(title, "title", 160) or objective[:80]
        initial_context = self._optional(initial_context, "initial_context")
        now = _now_iso()
        session = _Session(
            session_id=uuid.uuid4().hex,
            title=title,
            objective=objective,
            status=self.ACTIVE,
            started_at=now,
            updated_at=now,
        )
        self._event(session, "session_started", objective, {"title": title})
        if initial_context is not None:
            self._event(session, "context", initial_context)
        with self._lock:
            self._sessions[session.session_id] = session
            return self._snapshot(session)

    def get_session(self, session_id: str) -> AssistanceSessionSnapshot:
        with self._lock:
            return self._snapshot(self._get(session_id))

    def list_sessions(
        self,
        *,
        include_terminal: bool = True,
    ) -> tuple[AssistanceSessionSnapshot, ...]:
        with self._lock:
            items = [
                self._snapshot(session)
                for session in self._sessions.values()
                if include_terminal or session.status not in self._TERMINAL
            ]
        items.sort(key=lambda item: item.updated_at, reverse=True)
        return tuple(items)

    def add_note(self, session_id: str, note: str) -> AssistanceSessionSnapshot:
        note = self._clean(note, "note")
        with self._lock:
            session = self._get(session_id)
            self._ensure_open(session)
            session.notes.append(note)
            self._event(session, "note", note)
            return self._snapshot(session)

    def set_current_step(self, session_id: str, step: str) -> AssistanceSessionSnapshot:
        step = self._clean(step, "step")
        with self._lock:
            session = self._get(session_id)
            self._ensure_open(session)
            session.current_step = step
            self._event(session, "current_step", step)
            return self._snapshot(session)

    def add_blocker(self, session_id: str, blocker: str) -> AssistanceSessionSnapshot:
        blocker = self._clean(blocker, "blocker")
        with self._lock:
            session = self._get(session_id)
            self._ensure_open(session)
            if all(item.casefold() != blocker.casefold() for item in session.blockers):
                session.blockers.append(blocker)
            self._event(session, "blocker_added", blocker)
            return self._snapshot(session)

    def resolve_blocker(self, session_id: str, blocker: str) -> AssistanceSessionSnapshot:
        blocker = self._clean(blocker, "blocker")
        with self._lock:
            session = self._get(session_id)
            original = len(session.blockers)
            session.blockers = [
                item for item in session.blockers if item.casefold() != blocker.casefold()
            ]
            if len(session.blockers) == original:
                raise LiveAssistanceAgentError("O bloqueio informado não está registrado.")
            self._event(session, "blocker_resolved", blocker)
            return self._snapshot(session)

    @staticmethod
    def _ensure_open(session: _Session) -> None:
        if session.status in LiveAssistanceAgent._TERMINAL:
            raise LiveAssistanceAgentError("A sessão já foi encerrada.")

    def pause_session(self, session_id: str, reason: str | None = None) -> AssistanceSessionSnapshot:
        reason = self._optional(reason, "reason")
        with self._lock:
            session = self._get(session_id)
            self._ensure_open(session)
            session.status = self.PAUSED
            self._event(session, "session_paused", reason or "Sessão pausada.")
            return self._snapshot(session)

    def resume_session(self, session_id: str) -> AssistanceSessionSnapshot:
        with self._lock:
            session = self._get(session_id)
            self._ensure_open(session)
            session.status = self.ACTIVE
            self._event(session, "session_resumed", "Sessão retomada.")
            return self._snapshot(session)

    def complete_session(
        self,
        session_id: str,
        final_note: str | None = None,
    ) -> AssistanceSessionSnapshot:
        final_note = self._optional(final_note, "final_note")
        with self._lock:
            session = self._get(session_id)
            if session.status == self.CANCELLED:
                raise LiveAssistanceAgentError("Uma sessão cancelada não pode ser concluída.")
            session.status = self.COMPLETED
            if final_note is not None:
                session.notes.append(final_note)
            self._event(session, "session_completed", final_note or "Sessão concluída.")
            return self._snapshot(session)

    def cancel_session(self, session_id: str, reason: str) -> AssistanceSessionSnapshot:
        reason = self._clean(reason, "reason")
        with self._lock:
            session = self._get(session_id)
            if session.status == self.COMPLETED:
                raise LiveAssistanceAgentError("Uma sessão concluída não pode ser cancelada.")
            session.status = self.CANCELLED
            self._event(session, "session_cancelled", reason)
            return self._snapshot(session)

    def _context(self, session: _Session) -> str:
        lines = [
            f"Sessão: {session.session_id}",
            f"Título: {session.title}",
            f"Objetivo: {session.objective}",
            f"Status: {session.status}",
            f"Etapa atual: {session.current_step or '(não definida)'}",
            "Bloqueios: " + ("; ".join(session.blockers) if session.blockers else "(nenhum)"),
            "Notas: " + ("; ".join(session.notes) if session.notes else "(nenhuma)"),
            "",
            "Eventos recentes:",
        ]
        lines.extend(f"- [{event.event_type}] {event.content}" for event in session.events)
        text = "\n".join(lines)
        return text if len(text) <= self.max_context_characters else text[-self.max_context_characters :]

    @classmethod
    def _parse_reply(cls, session_id: str, raw: str) -> AssistanceReply:
        raw = cls._clean(raw, "llm_response", 50_000)
        cleaned = raw.strip()
        if cleaned.startswith("```"):
            cleaned = cleaned.strip("`").strip()
            if cleaned.casefold().startswith("json"):
                cleaned = cleaned[4:].strip()
        try:
            payload = json.loads(cleaned)
        except json.JSONDecodeError as error:
            raise LiveAssistanceAgentError("O modelo não retornou JSON válido.") from error
        if not isinstance(payload, dict):
            raise LiveAssistanceAgentError("A resposta do modelo não é um objeto JSON.")

        reply = cls._clean(payload.get("reply", ""), "reply")
        next_step = cls._optional(payload.get("suggested_next_step"), "suggested_next_step")
        raw_blockers = payload.get("detected_blockers", []) or []
        if not isinstance(raw_blockers, list):
            raise LiveAssistanceAgentError("detected_blockers deve ser uma lista.")
        blockers: list[str] = []
        for item in raw_blockers:
            blocker = cls._clean(item, "detected_blocker", 1_000)
            if blocker.casefold() not in {value.casefold() for value in blockers}:
                blockers.append(blocker)
        status = str(payload.get("session_status", cls.ACTIVE)).strip().casefold()
        if status not in {cls.ACTIVE, cls.PAUSED, cls.COMPLETED}:
            status = cls.ACTIVE
        return AssistanceReply(
            session_id=session_id,
            reply=reply,
            suggested_next_step=next_step,
            detected_blockers=tuple(blockers),
            session_status=status,
        )

    def assist(self, session_id: str, user_update: str) -> AssistanceReply:
        user_update = self._clean(user_update, "user_update")
        with self._lock:
            session = self._get(session_id)
            self._ensure_open(session)
            if session.status == self.PAUSED:
                raise LiveAssistanceAgentError("A sessão está pausada.")
            self._event(session, "user_update", user_update)
            context = self._context(session)

        try:
            raw = self.llm.chat(
                (
                    {"role": "system", "content": self._SYSTEM_PROMPT},
                    {"role": "user", "content": context},
                )
            )
            reply = self._parse_reply(session_id, raw)
        except LiveAssistanceAgentError:
            raise
        except Exception as error:
            raise LiveAssistanceAgentError(
                f"Não foi possível obter orientação do modelo: {error}"
            ) from error

        with self._lock:
            session = self._get(session_id)
            for blocker in reply.detected_blockers:
                if all(item.casefold() != blocker.casefold() for item in session.blockers):
                    session.blockers.append(blocker)
            if reply.suggested_next_step is not None:
                session.current_step = reply.suggested_next_step
            session.status = reply.session_status
            self._event(
                session,
                "assistant_reply",
                reply.reply,
                {
                    "suggested_next_step": reply.suggested_next_step,
                    "detected_blockers": list(reply.detected_blockers),
                    "session_status": reply.session_status,
                },
            )
        return reply

    def session_events(
        self,
        session_id: str,
        *,
        limit: int | None = None,
    ) -> tuple[AssistanceEvent, ...]:
        if limit is not None and limit <= 0:
            raise LiveAssistanceAgentError("O limite deve ser maior que zero.")
        with self._lock:
            session = self._get(session_id)
            values = session.events[-limit:] if limit is not None else session.events
            return tuple(values)

    def summary(self, session_id: str) -> str:
        with self._lock:
            session = self._get(session_id)
            snapshot = self._snapshot(session)
            events = tuple(session.events)
        timeline = "\n\n".join(event.format_report() for event in events) or "(nenhum evento)"
        return f"{snapshot.format_report()}\n\nLinha do tempo:\n{timeline}"