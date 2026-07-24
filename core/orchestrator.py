from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Sequence

from agents.automation_agent import (
    AutomationAgent,
    AutomationAgentError,
)
from agents.coding_agent import CodingAgent, CodingAgentError
from agents.data_agent import DataAgent, DataAgentError
from agents.file_agent import FileAgent, FileAgentError
from agents.live_assistance_agent import (
    LiveAssistanceAgent,
    LiveAssistanceAgentError,
)
from agents.programming_agent import (
    ProgrammingAgent,
    ProgrammingAgentError,
)
from agents.rag_agent import (
    RAGAgent,
    RAGAgentError,
)
from agents.security_agent import SecurityAgent, SecurityAgentError
from agents.web_agent import WebAgent, WebAgentError
from app.config import Settings
from core.permission_manager import PermissionManagerError
from core.planning import PlanningError, RiskLevel
from core.recovery import RecoveryError
from core.runtime import (
    CoreRuntime,
    CoreRuntimeConfig,
    CoreRuntimeError,
)
from core.task_executor import TaskExecutorError
from core.task_state import TaskStateError
from core.task_store import TaskStoreError
from core.tool_manager import ToolManagerError
from core.context import ConversationContext
from llm.context_builder import (
    ContextBudget,
    ContextBuildRequest,
    ContextBuildResult,
    ContextBuilder,
)
from llm.lm_studio_client import LMStudioClient
from llm.model_router import (
    ModelPreference,
    ModelRouter,
    NoMatchingModelError,
    RoutedChatResponse,
    RoutingTask,
)
from llm.ollama_client import (
    OllamaClient,
    OllamaError,
)
from llm.prompts import SYSTEM_PROMPT
from llm.provider import (
    GenerationOptions,
    LLMProviderError,
)
from llm.provider_manager import (
    NoAvailableProviderError,
    ProviderManager,
    ProviderManagerConfig,
)
from llm.vllm_client import VLLMClient
from memory import (
    LongTermMemoryContextProvider,
    MemoryContextConfig,
    MemoryKind,
    MemorySensitivity,
    MemoryStatus,
    create_default_memory_service,
)
from memory.sqlite_store import SQLiteStore
from modes import (
    ModePreference,
    OnlineAction,
    OperationModeConfig,
    OperationModeError,
    OperationModeManager,
    PrivacyContext,
)
from rag.chunker import ChunkingConfig
from rag.retriever import RetrieverConfig
from rag.service import RAGServiceConfig
from security.audit_log import AuditLogger
from security.defender import DefenderScanner
from security.scanner import SecurityScanner
from tools.applications import (
    ApplicationError,
    ApplicationTool,
)
from tools.browser import (
    BrowserError,
    BrowserTool,
)
from tools.filesystem import FileSystemTool
from tools.python_runner import (
    PythonRunner,
    PythonRunnerError,
)
from tools.processes import (
    ProcessConfirmationRequired,
    ProcessError,
    ProcessTool,
)
from tools.terminal import (
    TerminalConfirmationRequired,
    TerminalError,
    TerminalPermissionError,
    TerminalTool,
)


ROUTER_PROMPT = """
Você é o roteador de ferramentas do Alfred.

Analise o pedido do usuário e responda somente com um objeto JSON válido.
Não use Markdown, blocos de código ou texto fora do JSON.

Formato obrigatório:

{
  "action": "chat",
  "arguments": {},
  "reason": "motivo resumido"
}

Ações permitidas:

1. chat

Use para conversas, explicações, dúvidas, conselhos,
programação teórica ou pedidos que não precisem de ferramentas.

2. list_directory

Lista arquivos e pastas do computador.

Argumentos:

{
  "path": "caminho da pasta"
}

3. read_file

Lê um arquivo de texto.

Argumentos:

{
  "path": "caminho do arquivo"
}

4. scan_file

Executa somente a análise heurística local de um arquivo.

Argumentos:

{
  "path": "caminho do arquivo"
}

5. defender_scan

Verifica um arquivo com o Microsoft Defender.

Argumentos:

{
  "path": "caminho do arquivo"
}

6. full_security_scan

Combina análise heurística e Microsoft Defender.

Argumentos:

{
  "path": "caminho do arquivo"
}

7. open_application

Abre um aplicativo instalado.

Argumentos:

{
  "application": "nome do aplicativo",
  "argument": "arquivo ou pasta opcional"
}

8. open_site

Abre um site no navegador padrão.

Argumentos:

{
  "destination": "nome do site, domínio ou URL"
}

9. web_search

Abre uma pesquisa no navegador.

Argumentos:

{
  "query": "texto da pesquisa",
  "engine": "google"
}

O mecanismo é opcional. Use Google por padrão.

10. check_python_syntax

Verifica a sintaxe e a política estática de um arquivo Python,
sem executar o programa.

Argumentos:

{
  "file_path": "caminho do arquivo .py"
}

11. run_python_file

Executa um arquivo Python.
A execução exigirá confirmação explícita.

Argumentos:

{
  "file_path": "caminho do arquivo .py",
  "arguments": ["argumento opcional"],
  "working_directory": "pasta opcional"
}

12. run_python_code

Executa um pequeno trecho de código Python.
A execução exigirá confirmação explícita.

Argumentos:

{
  "code": "código Python",
  "working_directory": "pasta opcional"
}

13. run_command

Executa um único comando PowerShell quando nenhuma ferramenta
específica conseguir atender ao pedido.

Argumentos:

{
  "command": "um único comando PowerShell"
}

14. rag_status

Mostra o status do RAG, do Ollama, do modelo de embeddings
e do banco vetorial.

Use para pedidos como:

- mostre o status do RAG;
- o RAG está funcionando?;
- quantos documentos estão indexados?

Argumentos:

{}

15. rag_index_file

Indexa um arquivo no banco vetorial.

Use quando o usuário pedir para adicionar, indexar ou atualizar
um arquivo na memória documental.

Argumentos:

{
  "file_path": "caminho do arquivo"
}

16. rag_index_directory

Indexa os arquivos suportados de uma pasta.

Use quando o usuário pedir para indexar uma pasta,
projeto ou conjunto de documentos.

Argumentos:

{
  "directory_path": "caminho da pasta"
}

17. rag_search

Pesquisa trechos relevantes nos documentos indexados,
sem pedir ao Qwen que escreva uma resposta elaborada.

Use quando o usuário quiser ver os trechos, fontes,
resultados ou similaridades encontradas.

Argumentos:

{
  "query": "texto da pesquisa",
  "top_k": 5
}

top_k é opcional.

18. rag_answer

Responde uma pergunta usando os documentos indexados.

Use para pedidos como:

- responda usando meus documentos;
- o que meus arquivos dizem sobre isso?;
- consulte minha base;
- segundo os documentos indexados;
- pergunte aos meus documentos.

Argumentos:

{
  "question": "pergunta do usuário",
  "top_k": 5
}

top_k é opcional.

19. rag_list_sources

Lista os documentos presentes no índice vetorial.

Argumentos:

{}

20. rag_remove_source

Remove um documento do índice vetorial.

Isso remove somente os vetores e trechos armazenados.
Não apaga o arquivo original.

A operação exigirá confirmação explícita.

Argumentos:

{
  "file_path": "caminho do arquivo"
}

21. rag_clear_index

Remove todos os documentos e trechos do índice vetorial.

Não apaga os arquivos originais, mas a operação exigirá
confirmação explícita.

Argumentos:

{}

22. core_status

Mostra o status do novo Core: planejador, agentes, ferramentas e tarefas.

Argumentos:

{}

23. plan_task

Cria e persiste um plano multi-etapas para um pedido complexo.
Não executa as etapas automaticamente.

Argumentos:

{
  "request": "pedido completo do usuário"
}

24. task_status

Mostra o estado de uma tarefa persistida.

Argumentos:

{
  "task_id": "identificador da tarefa"
}

25. task_execute

Executa a próxima etapa, ou continua até encontrar bloqueio.

Argumentos:

{
  "task_id": "identificador da tarefa",
  "until_blocked": true
}

26. task_approve

Aprova a confirmação pendente de uma tarefa.

Argumentos:

{
  "task_id": "identificador da tarefa"
}

27. task_deny

Nega a confirmação pendente de uma tarefa.

Argumentos:

{
  "task_id": "identificador da tarefa",
  "reason": "motivo opcional"
}

28. task_pause

Pausa uma tarefa.

Argumentos:

{
  "task_id": "identificador da tarefa"
}

29. task_resume

Retoma uma tarefa pausada.

Argumentos:

{
  "task_id": "identificador da tarefa"
}

30. task_cancel

Cancela uma tarefa.

Argumentos:

{
  "task_id": "identificador da tarefa",
  "reason": "motivo opcional"
}

31. task_recover

Recupera com segurança uma tarefa interrompida.

Argumentos:

{
  "task_id": "identificador da tarefa"
}

32. task_list

Lista as tarefas persistidas.

Argumentos:

{}

33. memory_status

Mostra o status da memória pessoal de longo prazo.

Argumentos:

{}

34. memory_list

Lista memórias pessoais ativas.

Argumentos:

{
  "limit": 20
}

limit é opcional.

35. memory_search

Pesquisa fatos e preferências pessoais memorizados.

Argumentos:

{
  "query": "assunto procurado",
  "limit": 8
}

limit é opcional.

36. memory_remember

Salva explicitamente um fato, preferência, objetivo, projeto, rotina ou
restrição pessoal informado pelo usuário. Nunca use para senhas, tokens,
chaves privadas, dados bancários ou informações médicas.

Argumentos:

{
  "key": "nome curto da memória",
  "value": "informação que deve ser lembrada",
  "kind": "fact"
}

kind é opcional e pode ser identity, preference, fact, goal, project,
routine, constraint, relationship ou other.

37. memory_forget

Esquece memórias pessoais relacionadas a uma consulta.
A operação exige confirmação explícita.

Argumentos:

{
  "query": "informação que deve ser esquecida"
}

38. memory_clear

Esquece todas as memórias pessoais de longo prazo.
A operação exige confirmação explícita.

Argumentos:

{}

39. agents_status

Mostra o estado do agente de automação e do agente de assistência ao vivo.

Argumentos:

{}

40. live_assistance

Controla uma sessão temporária de assistência ao vivo.

Operações permitidas:
- start: inicia uma sessão;
- update: envia uma atualização e recebe um próximo passo;
- status: consulta uma sessão;
- note: adiciona uma nota;
- pause: pausa a sessão;
- resume: retoma a sessão;
- complete: conclui a sessão;
- cancel: cancela a sessão;
- summary: mostra o resumo completo;
- list: lista as sessões desta execução do Alfred.

Argumentos gerais:

{
  "operation": "start",
  "session_id": "id quando necessário",
  "objective": "objetivo para start",
  "title": "título opcional",
  "message": "atualização ou nota",
  "reason": "motivo opcional"
}

41. process_status

Mostra as capacidades e proteções da ferramenta de processos.

Argumentos:

{}

42. process_list

Lista processos do Windows com consumo de CPU e memória.

Argumentos:

{
  "query": "nome ou PID opcional",
  "sort_by": "memory",
  "descending": true,
  "limit": 20
}

sort_by pode ser memory, cpu, name ou pid.

43. process_info

Mostra detalhes de um processo específico.

Argumentos:

{
  "process_id": 1234
}

44. process_monitor

Acompanha CPU e memória de um processo por um período curto.

Argumentos:

{
  "process_id": 1234,
  "duration_seconds": 5,
  "interval_seconds": 1
}

45. process_terminate

Encerra um processo específico. A operação sempre exige autorização explícita.

Argumentos:

{
  "process_id": 1234,
  "force": false
}

46. mode_status

Mostra o modo atual, a conectividade e as regras online ativas.

Argumentos:

{
  "force_check": false
}

47. mode_set

Define a preferência de operação.

Argumentos:

{
  "preference": "auto"
}

preference pode ser auto, offline ou online.

48. privacy_check

Verifica se um conteúdo pode ser usado em uma ação online sem executá-la.

Argumentos:

{
  "text": "conteúdo a verificar",
  "online_action": "public_search",
  "confirmed_online": false
}

online_action pode ser public_search, open_public_site, remote_llm,
external_tts, external_stt ou generic_network.

Regras de segurança:

- Nunca afirme que uma ação foi executada.
- Apenas escolha a ferramenta.
- Prefira ferramentas específicas em vez de run_command.
- Para abrir programas, use open_application.
- Para abrir sites, use open_site.
- Para pesquisas públicas no navegador, use web_search.
- Para pesquisar documentos locais, use rag_search ou rag_answer.
- Para arquivos Python, use check_python_syntax ou run_python_file.
- Nunca gere comandos destrutivos.
- Nunca formate discos.
- Nunca desative antivírus ou firewall.
- Nunca altere contas, senhas ou permissões críticas.
- Nunca tente contornar confirmações.
- Gere somente um comando por solicitação.
- Não junte comandos com ponto e vírgula.
- Não use pipelines para esconder ações perigosas.
- Não confunda memória de conversa com documentos indexados.
- Nunca memorize senhas, tokens, chaves privadas ou segredos.
- memory_forget e memory_clear sempre exigem confirmação explícita.
- O agente de automação nunca aprova tarefas automaticamente.
- O agente de assistência ao vivo não executa ações no computador.
- process_terminate sempre exige autorização explícita.
- Nunca encerre processos críticos do Windows ou o próprio Alfred.
- Respeite o modo offline e nunca force uma operação online.
- Nunca envie segredos, tokens, senhas ou chaves para serviços externos.
- Dados pessoais, memória e conteúdo local exigem autorização online explícita.
- O LLM deve permanecer local por padrão.
- rag_clear_index não deve ser usado para apagar arquivos originais.
- rag_remove_source não deve ser usado para apagar arquivos originais.
- Quando faltar uma informação obrigatória, use chat.
""".strip()


TOOL_KEYWORDS = {
    "arquivo",
    "arquivos",
    "documento",
    "documentos",
    "pasta",
    "pastas",
    "diretório",
    "diretorio",
    "listar",
    "liste",
    "mostre",
    "ler",
    "leia",
    "abrir",
    "abra",
    "acesse",
    "acessar",
    "entre",
    "iniciar",
    "inicie",
    "executar",
    "execute",
    "rodar",
    "rode",
    "criar",
    "crie",
    "editar",
    "edite",
    "copiar",
    "copie",
    "mover",
    "mova",
    "apagar",
    "delete",
    "deletar",
    "terminal",
    "powershell",
    "programa",
    "aplicativo",
    "processo",
    "processos",
    "pid",
    "cpu",
    "ram",
    "consumo",
    "monitorar",
    "monitore",
    "encerrar processo",
    "finalizar processo",
    "vscode",
    "vs code",
    "visual studio code",
    "bloco de notas",
    "notepad",
    "calculadora",
    "paint",
    "explorador",
    "gerenciador de tarefas",
    "site",
    "navegador",
    "internet",
    "web",
    "youtube",
    "google",
    "gmail",
    "github",
    "amazon",
    "netflix",
    "twitch",
    "spotify",
    "whatsapp",
    "discord",
    "facebook",
    "instagram",
    "pesquisar",
    "pesquise",
    "procure",
    "procurar",
    "buscar",
    "busque",
    "pesquisa",
    "python",
    "script",
    "código",
    "codigo",
    "sintaxe",
    "compile",
    "compilar",
    "defender",
    "suspeito",
    "vírus",
    "virus",
    "segurança",
    "seguranca",
    "verificar",
    "verifique",
    "escanear",
    "scanear",
    "rag",
    "embedding",
    "embeddings",
    "vetor",
    "vetores",
    "vetorial",
    "indexar",
    "indexe",
    "indexado",
    "indexados",
    "tarefa",
    "tarefas",
    "plano",
    "planejar",
    "planeje",
    "pausar",
    "retomar",
    "recuperar",
    "core",
    "índice",
    "indice",
    "base de conhecimento",
    "base documental",
    "meus documentos",
    "meus arquivos",
    "fontes",
    "memória documental",
    "memoria documental",
    "memória pessoal",
    "memoria pessoal",
    "lembrar",
    "lembre",
    "lembre-se",
    "memorizar",
    "memorize",
    "guardar preferência",
    "guardar preferencia",
    "preferência",
    "preferencia",
    "esquecer",
    "esqueça",
    "esqueca",
    "agente",
    "agentes",
    "automação",
    "automacao",
    "assistência",
    "assistencia",
    "ao vivo",
    "sessão",
    "sessao",
    "acompanhar",
    "acompanhe",
    "offline",
    "online",
    "modo automático",
    "modo automatico",
    "conectividade",
    "privacidade",
    "dados pessoais",
}


ALLOWED_ACTIONS = {
    "chat",
    "list_directory",
    "read_file",
    "scan_file",
    "defender_scan",
    "full_security_scan",
    "open_application",
    "open_site",
    "web_search",
    "check_python_syntax",
    "run_python_file",
    "run_python_code",
    "run_command",
    "rag_status",
    "rag_index_file",
    "rag_index_directory",
    "rag_search",
    "rag_answer",
    "rag_list_sources",
    "rag_remove_source",
    "rag_clear_index",
    "core_status",
    "plan_task",
    "task_status",
    "task_execute",
    "task_approve",
    "task_deny",
    "task_pause",
    "task_resume",
    "task_cancel",
    "task_recover",
    "task_list",
    "memory_status",
    "memory_list",
    "memory_search",
    "memory_remember",
    "memory_forget",
    "memory_clear",
    "agents_status",
    "live_assistance",
    "process_status",
    "process_list",
    "process_info",
    "process_monitor",
    "process_terminate",
    "mode_status",
    "mode_set",
    "privacy_check",
}


class RoutedChatAdapter:
    """
    Adaptador compatível com componentes antigos que esperam
    somente chat(messages) -> str.

    Internamente usa o ModelRouter, registra a última rota e mantém
    fallback entre os provedores configurados.
    """

    def __init__(
        self,
        router: ModelRouter,
        *,
        task: RoutingTask,
        options: GenerationOptions,
        allow_degraded: bool,
    ) -> None:
        self.router = router
        self.task = task
        self.options = options
        self.allow_degraded = allow_degraded
        self.last_response: RoutedChatResponse | None = None

    def chat(
        self,
        messages: Sequence[Any],
    ) -> str:
        try:
            routed = self.router.chat_response(
                messages,
                task=self.task,
                local_only=True,
                allow_degraded=self.allow_degraded,
                options=self.options,
                fallback=True,
            )

        except (
            LLMProviderError,
            NoAvailableProviderError,
            NoMatchingModelError,
        ) as error:
            raise OllamaError(
                str(
                    error
                )
            ) from error

        self.last_response = routed
        return routed.response.content


class AlfredOrchestrator:
    def __init__(
        self,
        settings: Settings,
    ) -> None:
        self.settings = settings

        self.store = SQLiteStore(
            settings.database_path
        )

        self.audit_logger = AuditLogger(
            settings.audit_log_path
        )

        self.filesystem = FileSystemTool()
        self.security_scanner = SecurityScanner()
        self.defender_scanner = DefenderScanner()
        self.applications = ApplicationTool()
        self.processes = ProcessTool()
        self.browser = BrowserTool()

        self.python_runner = PythonRunner(
            audit_logger=self.audit_logger,
        )

        self.terminal = TerminalTool(
            audit_logger=self.audit_logger,
        )

        stored_messages = (
            self.store.get_recent_messages(
                settings.max_history_messages,
            )
        )

        self.context = ConversationContext(
            system_prompt=SYSTEM_PROMPT,
            stored_messages=stored_messages,
            max_history_messages=(
                settings.max_history_messages
            ),
        )

        providers: dict[str, Any] = {}

        if settings.ollama_enabled:
            providers["ollama"] = OllamaClient(
                url=settings.ollama_url,
                model=settings.model_name,
                timeout_seconds=(
                    settings.request_timeout_seconds
                ),
            )

        if settings.lm_studio_enabled:
            providers["lm_studio"] = LMStudioClient(
                base_url=settings.lm_studio_url,
                default_model=settings.lm_studio_model,
                api_key=settings.lm_studio_api_key,
                timeout_seconds=(
                    settings.request_timeout_seconds
                ),
            )

        if settings.vllm_enabled:
            providers["vllm"] = VLLMClient(
                base_url=settings.vllm_url,
                default_model=settings.vllm_model,
                api_key=settings.vllm_api_key,
                timeout_seconds=(
                    settings.request_timeout_seconds
                ),
            )

        self.provider_manager = ProviderManager(
            providers,
            config=ProviderManagerConfig(
                preferred_order=(
                    settings.enabled_llm_providers
                ),
                health_cache_ttl_seconds=(
                    settings.llm_health_cache_seconds
                ),
                health_workers=(
                    settings.llm_health_workers
                ),
                skip_known_offline=True,
                allow_degraded=(
                    settings.llm_allow_degraded
                ),
                refresh_health_before_fallback=True,
            ),
        )

        all_routing_tasks = frozenset(
            RoutingTask
        )
        full_capabilities = frozenset(
            {
                "chat",
                "reasoning",
                "code",
            }
        )
        model_by_provider = {
            "ollama": settings.model_name,
            "lm_studio": settings.lm_studio_model,
            "vllm": settings.vllm_model,
        }

        preferences = tuple(
            ModelPreference(
                provider=provider_name,
                model=model_by_provider[
                    provider_name
                ],
                priority=(
                    10
                    + (
                        index
                        * 10
                    )
                ),
                capabilities=full_capabilities,
                context_window=(
                    settings.llm_context_tokens
                ),
                tasks=all_routing_tasks,
                enabled=True,
                local=True,
                metadata={
                    "configured_by": "app.config",
                },
            )
            for index, provider_name in enumerate(
                settings.enabled_llm_providers
            )
        )

        self.model_router = ModelRouter(
            self.provider_manager,
            preferences=preferences,
        )

        self.context_budget = ContextBudget(
            maximum_tokens=(
                settings.llm_context_tokens
            ),
            reserved_completion_tokens=(
                settings.llm_reserved_completion_tokens
            ),
            minimum_recent_messages=min(
                6,
                settings.max_history_messages,
            ),
        )
        self.context_builder = ContextBuilder(
            default_system_prompt=SYSTEM_PROMPT,
            default_budget=self.context_budget,
        )
        self.last_context_build: (
            ContextBuildResult | None
        ) = None

        completion_tokens = (
            settings.llm_reserved_completion_tokens
        )
        common_timeout = (
            settings.request_timeout_seconds
        )

        self.llm = RoutedChatAdapter(
            self.model_router,
            task=RoutingTask.GENERAL,
            options=GenerationOptions(
                temperature=0.4,
                max_tokens=completion_tokens,
                timeout_seconds=common_timeout,
            ),
            allow_degraded=(
                settings.llm_allow_degraded
            ),
        )
        self.planning_llm = RoutedChatAdapter(
            self.model_router,
            task=RoutingTask.PLANNING,
            options=GenerationOptions(
                temperature=0.1,
                max_tokens=completion_tokens,
                timeout_seconds=common_timeout,
            ),
            allow_degraded=(
                settings.llm_allow_degraded
            ),
        )
        self.coding_llm = RoutedChatAdapter(
            self.model_router,
            task=RoutingTask.CODING,
            options=GenerationOptions(
                temperature=0.2,
                max_tokens=completion_tokens,
                timeout_seconds=common_timeout,
            ),
            allow_degraded=(
                settings.llm_allow_degraded
            ),
        )
        self.rag_llm = RoutedChatAdapter(
            self.model_router,
            task=RoutingTask.RAG,
            options=GenerationOptions(
                temperature=0.2,
                max_tokens=completion_tokens,
                timeout_seconds=common_timeout,
            ),
            allow_degraded=(
                settings.llm_allow_degraded
            ),
        )

        memory_database_path = Path(
            settings.database_path
        ).expanduser().resolve().with_name(
            "memory.db"
        )

        self.memory_service = (
            create_default_memory_service(
                memory_database_path,
                chat_provider=self.llm,
            )
        )
        self.long_term_memory_context = (
            LongTermMemoryContextProvider(
                self.memory_service,
                config=MemoryContextConfig(
                    title="Memória pessoal relevante",
                    priority=20,
                    required=False,
                    limit=8,
                    maximum_characters=2400,
                    subject="user",
                ),
            )
        )
        self.last_memory_context = None
        self.last_memory_learning: tuple[Any, ...] = ()
        self.last_memory_error: str | None = None

        rag_config = RAGServiceConfig(
            database_path=(
                settings.vector_database_path
            ),
            ollama_base_url=(
                settings.ollama_base_url
            ),
            embedding_model=(
                settings.embedding_model_name
            ),
            collection=(
                settings.rag_collection
            ),
            chunking=ChunkingConfig(
                chunk_size_chars=(
                    settings.rag_chunk_size_chars
                ),
                overlap_chars=(
                    settings.rag_overlap_chars
                ),
                min_chunk_chars=(
                    settings.rag_min_chunk_chars
                ),
            ),
            retriever=RetrieverConfig(
                top_k=settings.rag_top_k,
                minimum_score=(
                    settings.rag_minimum_score
                ),
                max_context_chars=(
                    settings.rag_max_context_chars
                ),
                include_metadata=True,
            ),
            embedding_timeout_seconds=(
                settings.embedding_timeout_seconds
            ),
            embedding_batch_size=(
                settings.rag_embedding_batch_size
            ),
        )

        self.rag_agent = RAGAgent(
            config=rag_config
        )

        self.programming_agent = ProgrammingAgent(
            self.coding_llm
        )
        self.coding_agent = CodingAgent(
            self.programming_agent
        )
        self.data_agent = DataAgent()
        self.file_agent = FileAgent()
        self.security_agent = SecurityAgent(
            self.security_scanner,
            self.defender_scanner,
        )
        self.web_agent = WebAgent(
            self.browser
        )

        self.mode_manager = OperationModeManager(
            config=OperationModeConfig(
                preference=ModePreference.AUTO,
                automatic_detection=True,
                start_monitor_automatically=True,
                local_llm_preferred=True,
                remote_llm_enabled=False,
            )
        )
        initial_mode_status = self.mode_manager.status(
            force_check=False
        )

        task_database_path = Path(
            settings.database_path
        ).expanduser().resolve().with_name(
            "tasks.db"
        )

        self.core_runtime = CoreRuntime(
            config=CoreRuntimeConfig(
                database_path=task_database_path,
                online_available=(
                    initial_mode_status.online_tools_available
                ),
                recover_on_start=False,
            )
        )
        self.mode_manager.attach_core_runtime(
            self.core_runtime
        )
        self._register_core_tools()
        self.core_runtime.configure_planner(
            self.planning_llm
        )

        self.automation_agent = AutomationAgent(
            self.core_runtime
        )
        self.live_assistance_agent = LiveAssistanceAgent(
            self.llm
        )

        self.pending_action: (
            dict[str, Any] | None
        ) = None

        self.pending_reason: str | None = None

    def _register_core_tools(self) -> None:
        register = self.core_runtime.register_tool

        register(
            name="list_directory",
            description="Lista o conteúdo de uma pasta permitida.",
            handler=self._core_list_directory,
            risk_level=RiskLevel.LOW,
            allowed_agents={"file"},
            refresh_planner=False,
        )
        register(
            name="read_file",
            description="Lê um arquivo de texto permitido.",
            handler=self._core_read_file,
            risk_level=RiskLevel.LOW,
            allowed_agents={"file"},
            refresh_planner=False,
        )
        register(
            name="file_information",
            description="Consulta metadados de um arquivo permitido.",
            handler=self._core_file_information,
            risk_level=RiskLevel.LOW,
            allowed_agents={"file"},
            refresh_planner=False,
        )
        register(
            name="search_text",
            description="Pesquisa texto em arquivos de uma pasta permitida.",
            handler=self._core_search_text,
            risk_level=RiskLevel.LOW,
            allowed_agents={"file"},
            refresh_planner=False,
        )
        register(
            name="analyze_data_file",
            description="Analisa CSV, TSV, JSON ou JSONL em modo leitura.",
            handler=self._core_analyze_data_file,
            risk_level=RiskLevel.LOW,
            allowed_agents={"data"},
            refresh_planner=False,
        )
        register(
            name="analyze_code_file",
            description="Analisa um arquivo de código sem alterá-lo.",
            handler=self._core_analyze_code_file,
            risk_level=RiskLevel.LOW,
            allowed_agents={"coding"},
            refresh_planner=False,
        )
        register(
            name="generate_code_file",
            description="Gera uma proposta completa de arquivo sem gravá-la.",
            handler=self._core_generate_code_file,
            risk_level=RiskLevel.LOW,
            allowed_agents={"coding"},
            refresh_planner=False,
        )
        register(
            name="revise_code_file",
            description="Gera uma proposta revisada sem alterar o original.",
            handler=self._core_revise_code_file,
            risk_level=RiskLevel.LOW,
            allowed_agents={"coding"},
            refresh_planner=False,
        )
        register(
            name="scan_file",
            description="Executa análise heurística local de um arquivo.",
            handler=self._core_scan_file,
            risk_level=RiskLevel.LOW,
            allowed_agents={"security"},
            refresh_planner=False,
        )
        register(
            name="defender_scan",
            description="Verifica um arquivo com o Microsoft Defender.",
            handler=self._core_defender_scan,
            risk_level=RiskLevel.LOW,
            allowed_agents={"security"},
            refresh_planner=False,
        )
        register(
            name="full_security_scan",
            description="Combina scanner heurístico e Microsoft Defender.",
            handler=self._core_full_security_scan,
            risk_level=RiskLevel.LOW,
            allowed_agents={"security"},
            refresh_planner=False,
        )
        register(
            name="open_site",
            description="Abre um site público no navegador padrão.",
            handler=self._core_open_site,
            risk_level=RiskLevel.LOW,
            allowed_agents={"web"},
            requires_online=True,
            refresh_planner=False,
        )
        register(
            name="web_search",
            description="Abre uma pesquisa pública no navegador.",
            handler=self._core_web_search,
            risk_level=RiskLevel.LOW,
            allowed_agents={"web"},
            requires_online=True,
            refresh_planner=False,
        )
        register(
            name="rag_status",
            description="Mostra o status do sistema RAG.",
            handler=self.rag_status,
            risk_level=RiskLevel.LOW,
            allowed_agents={"rag"},
            refresh_planner=False,
        )
        register(
            name="rag_index_file",
            description="Indexa um arquivo permitido no banco vetorial.",
            handler=self.rag_index_file,
            risk_level=RiskLevel.MEDIUM,
            allowed_agents={"rag"},
            refresh_planner=False,
        )
        register(
            name="rag_index_directory",
            description="Indexa os arquivos suportados de uma pasta.",
            handler=self.rag_index_directory,
            risk_level=RiskLevel.MEDIUM,
            allowed_agents={"rag"},
            refresh_planner=False,
        )
        register(
            name="rag_search",
            description="Pesquisa trechos no índice vetorial.",
            handler=self.rag_search,
            risk_level=RiskLevel.LOW,
            allowed_agents={"rag"},
            refresh_planner=False,
        )
        register(
            name="rag_answer",
            description="Responde usando documentos indexados.",
            handler=self.rag_answer,
            risk_level=RiskLevel.LOW,
            allowed_agents={"rag"},
            refresh_planner=False,
        )
        register(
            name="rag_list_sources",
            description="Lista as fontes presentes no índice vetorial.",
            handler=self.rag_list_sources,
            risk_level=RiskLevel.LOW,
            allowed_agents={"rag"},
            refresh_planner=False,
        )
        register(
            name="rag_remove_source",
            description="Remove uma fonte do índice sem apagar o original.",
            handler=self.rag_remove_source,
            risk_level=RiskLevel.HIGH,
            requires_confirmation=True,
            allowed_agents={"rag"},
            refresh_planner=False,
        )
        register(
            name="rag_clear_index",
            description="Remove todos os trechos do índice vetorial.",
            handler=self.rag_clear_index,
            risk_level=RiskLevel.CRITICAL,
            requires_confirmation=True,
            allowed_agents={"rag"},
            refresh_planner=False,
        )
        register(
            name="open_application",
            description="Abre um aplicativo permitido do Windows.",
            handler=self.open_application,
            risk_level=RiskLevel.MEDIUM,
            requires_confirmation=True,
            allowed_agents={"core"},
            refresh_planner=False,
        )
        register(
            name="check_python_syntax",
            description="Verifica sintaxe e política de um arquivo Python.",
            handler=self.check_python_syntax,
            risk_level=RiskLevel.LOW,
            allowed_agents={"core"},
            refresh_planner=False,
        )
        register(
            name="run_python_file",
            description="Executa a cópia exata aprovada de um arquivo Python.",
            handler=self.run_python_file,
            risk_level=RiskLevel.HIGH,
            requires_confirmation=True,
            allowed_agents={"core"},
            sensitive_parameters={"arguments"},
            refresh_planner=False,
        )
        register(
            name="run_python_code",
            description="Executa um trecho Python aprovado pelo usuário.",
            handler=self.run_python_code,
            risk_level=RiskLevel.HIGH,
            requires_confirmation=True,
            allowed_agents={"core"},
            sensitive_parameters={"code"},
            refresh_planner=False,
        )
        register(
            name="run_command",
            description="Executa um comando PowerShell aprovado e permitido.",
            handler=self._core_run_command,
            risk_level=RiskLevel.HIGH,
            requires_confirmation=True,
            allowed_agents={"core"},
            sensitive_parameters={"command"},
            refresh_planner=False,
        )
        register(
            name="process_status",
            description="Mostra o estado da ferramenta de processos.",
            handler=self.process_status,
            risk_level=RiskLevel.LOW,
            allowed_agents={"core"},
            refresh_planner=False,
        )
        register(
            name="process_list",
            description="Lista processos e consumo de CPU e memória.",
            handler=self.list_processes,
            risk_level=RiskLevel.LOW,
            allowed_agents={"core"},
            refresh_planner=False,
        )
        register(
            name="process_info",
            description="Consulta detalhes de um processo pelo PID.",
            handler=self.process_information,
            risk_level=RiskLevel.LOW,
            allowed_agents={"core"},
            refresh_planner=False,
        )
        register(
            name="process_monitor",
            description="Acompanha CPU e memória de um processo.",
            handler=self.monitor_process,
            risk_level=RiskLevel.LOW,
            allowed_agents={"core"},
            refresh_planner=False,
        )
        register(
            name="process_terminate",
            description="Encerra um processo específico do Windows.",
            handler=self._core_terminate_process,
            risk_level=RiskLevel.HIGH,
            requires_confirmation=True,
            allowed_agents={"core"},
            refresh_planner=False,
        )
        register(
            name="memory_status",
            description="Mostra o status da memória pessoal de longo prazo.",
            handler=self.memory_status,
            risk_level=RiskLevel.LOW,
            allowed_agents={"core"},
            refresh_planner=False,
        )
        register(
            name="memory_list",
            description="Lista as memórias pessoais ativas.",
            handler=self.list_long_term_memories,
            risk_level=RiskLevel.LOW,
            allowed_agents={"core"},
            refresh_planner=False,
        )
        register(
            name="memory_search",
            description="Pesquisa memórias pessoais relevantes.",
            handler=self.search_memory,
            risk_level=RiskLevel.LOW,
            allowed_agents={"core"},
            refresh_planner=False,
        )
        register(
            name="memory_remember",
            description="Salva explicitamente uma memória pessoal permitida.",
            handler=self.remember_memory,
            risk_level=RiskLevel.LOW,
            allowed_agents={"core"},
            sensitive_parameters={"value"},
            refresh_planner=False,
        )
        register(
            name="memory_forget",
            description="Esquece memórias pessoais relacionadas a uma consulta.",
            handler=self.forget_memory,
            risk_level=RiskLevel.HIGH,
            requires_confirmation=True,
            allowed_agents={"core"},
            refresh_planner=False,
        )
        register(
            name="memory_clear",
            description="Esquece todas as memórias pessoais de longo prazo.",
            handler=self.clear_long_term_memory,
            risk_level=RiskLevel.CRITICAL,
            requires_confirmation=True,
            allowed_agents={"core"},
            refresh_planner=False,
        )

    def _core_list_directory(self, path: str) -> str:
        return self.file_agent.list_directory(
            path
        ).format_report()

    def _core_read_file(self, path: str) -> str:
        return self.file_agent.read_text_file(
            path
        ).format_report()

    def _core_file_information(self, file_path: str) -> str:
        return self.file_agent.file_information(
            file_path
        ).format_report()

    def _core_search_text(
        self,
        directory_path: str,
        query: str,
        *,
        recursive: bool = True,
        case_sensitive: bool = False,
    ) -> str:
        return self.file_agent.search_text(
            directory_path,
            query,
            recursive=recursive,
            case_sensitive=case_sensitive,
        ).format_report()

    def _core_analyze_data_file(
        self,
        file_path: str,
        *,
        delimiter: str | None = None,
    ) -> str:
        return self.data_agent.analyze_file(
            file_path,
            delimiter=delimiter,
        ).format_report()

    def _core_analyze_code_file(
        self,
        file_path: str,
        *,
        instruction: str | None = None,
    ) -> str:
        return self.coding_agent.analyze_report(
            file_path,
            instruction=instruction,
        )

    def _core_generate_code_file(
        self,
        file_path: str,
        requirements: str,
        *,
        project_context: str | None = None,
    ) -> str:
        return self.coding_agent.generate_report(
            file_path,
            requirements,
            project_context=project_context,
            include_content=True,
        )

    def _core_revise_code_file(
        self,
        file_path: str,
        request: str,
    ) -> str:
        return self.coding_agent.revise_report(
            file_path,
            request,
            include_content=True,
        )

    def _core_scan_file(self, path: str) -> str:
        return self.security_agent.heuristic_scan(
            path
        ).format_report()

    def _core_defender_scan(self, path: str) -> str:
        return self.security_agent.defender_scan(
            path
        ).format_report()

    def _core_full_security_scan(self, path: str) -> str:
        return self.security_agent.full_scan(
            path
        ).format_report()

    def _core_open_site(self, destination: str) -> str:
        return self.web_agent.open_site(
            destination
        ).format_report()

    def _core_web_search(
        self,
        query: str,
        *,
        engine: str = "google",
    ) -> str:
        return self.web_agent.search(
            query,
            engine=engine,
        ).format_report()

    def _core_run_command(
        self,
        command: str,
        *,
        working_directory: str | None = None,
    ) -> str:
        return self.run_command(
            command,
            confirmed=True,
            working_directory=working_directory,
        )

    def _core_terminate_process(
        self,
        process_id: int,
        *,
        force: bool = False,
    ) -> str:
        information = self.processes.process_information(
            int(process_id),
            sample_seconds=0,
        )
        result = self.processes.terminate_process(
            int(process_id),
            confirmed=True,
            force=bool(force),
            expected_create_time=information.create_time,
        )
        return result.format_report()

    def _learn_long_term_memory(
        self,
        user_message: str,
    ) -> None:
        try:
            extraction, writes = (
                self.memory_service.learn_from_message(
                    user_message,
                    source="conversation",
                )
            )
            self.last_memory_learning = tuple(
                writes
            )
            self.last_memory_error = None

        except Exception as error:
            # Falha na memória não pode interromper o diálogo principal.
            self.last_memory_learning = ()
            self.last_memory_error = str(
                error
            )

    def _memory_context_sections(
        self,
        user_message: str,
    ) -> tuple[Any, ...]:
        try:
            result = (
                self.long_term_memory_context.retrieve(
                    user_message
                )
            )
            self.last_memory_context = result
            self.last_memory_error = None

            if not result.text:
                return ()

            section = ContextBuilder.memory_section(
                result.text,
                title=(
                    self.long_term_memory_context
                    .config
                    .title
                ),
                priority=(
                    self.long_term_memory_context
                    .config
                    .priority
                ),
                required=(
                    self.long_term_memory_context
                    .config
                    .required
                ),
                source="long_term_memory",
            )
            return (section,)

        except Exception as error:
            # A conversa continua mesmo se a recuperação falhar.
            self.last_memory_context = None
            self.last_memory_error = str(
                error
            )
            return ()

    def _remember_exchange(
        self,
        user_message: str,
        assistant_message: str,
        *,
        learn_from_user: bool = True,
    ) -> None:
        self.context.add(
            "user",
            user_message,
        )

        self.store.add_message(
            "user",
            user_message,
        )

        self.context.add(
            "assistant",
            assistant_message,
        )

        self.store.add_message(
            "assistant",
            assistant_message,
        )

        if learn_from_user:
            self._learn_long_term_memory(
                user_message
            )

    def _chat(
        self,
        user_message: str,
    ) -> str:
        memory_sections = (
            self._memory_context_sections(
                user_message
            )
        )

        self.last_context_build = (
            self.context_builder.build(
                ContextBuildRequest(
                    user_message=user_message,
                    system_prompt=SYSTEM_PROMPT,
                    conversation=tuple(
                        self.context.messages
                    ),
                    sections=memory_sections,
                    budget=self.context_budget,
                )
            )
        )

        assistant_message = self.llm.chat(
            self.last_context_build.messages
        )

        self._remember_exchange(
            user_message,
            assistant_message,
        )

        return assistant_message

    @staticmethod
    def _looks_like_tool_request(
        message: str,
    ) -> bool:
        normalized = message.casefold()

        return any(
            keyword in normalized
            for keyword in TOOL_KEYWORDS
        )

    def _recent_context_text(self) -> str:
        recent_messages = (
            self.context.messages[-6:]
        )

        if not recent_messages:
            return "(sem contexto anterior)"

        lines: list[str] = []

        for message in recent_messages:
            role = message.get(
                "role",
                "unknown",
            )

            content = message.get(
                "content",
                "",
            ).strip()

            if content:
                lines.append(
                    f"{role}: {content}"
                )

        return (
            "\n".join(lines)
            or "(sem contexto anterior)"
        )

    @staticmethod
    def _extract_json_object(
        text: str,
    ) -> dict[str, Any]:
        cleaned = text.strip()

        if cleaned.startswith("```"):
            cleaned = re.sub(
                r"^```(?:json)?\s*",
                "",
                cleaned,
                flags=re.IGNORECASE,
            )

            cleaned = re.sub(
                r"\s*```$",
                "",
                cleaned,
            )

        try:
            parsed = json.loads(
                cleaned
            )

        except json.JSONDecodeError:
            match = re.search(
                r"\{.*\}",
                cleaned,
                flags=re.DOTALL,
            )

            if not match:
                raise ValueError(
                    "O modelo não retornou "
                    "um plano JSON válido."
                )

            parsed = json.loads(
                match.group(0)
            )

        if not isinstance(
            parsed,
            dict,
        ):
            raise ValueError(
                "O plano retornado não é "
                "um objeto JSON."
            )

        return parsed

    def _plan_action(
        self,
        user_message: str,
    ) -> dict[str, Any]:
        planner_messages = (
            self.context_builder.build_messages(
                user_message=(
                    "Contexto recente:\n"
                    f"{self._recent_context_text()}\n\n"
                    "Pedido atual:\n"
                    f"{user_message}"
                ),
                system_prompt=ROUTER_PROMPT,
                conversation=(),
                budget=self.context_budget,
            )
        )

        planner_response = self.planning_llm.chat(
            planner_messages,
        )

        plan = self._extract_json_object(
            planner_response
        )

        action = str(
            plan.get(
                "action",
                "chat",
            )
        ).strip()

        if action not in ALLOWED_ACTIONS:
            return {
                "action": "chat",
                "arguments": {},
                "reason": (
                    "A ação escolhida "
                    "não é permitida."
                ),
            }

        arguments = plan.get(
            "arguments",
            {},
        )

        if not isinstance(
            arguments,
            dict,
        ):
            arguments = {}

        return {
            "action": action,
            "arguments": arguments,
            "reason": str(
                plan.get(
                    "reason",
                    "",
                )
            ).strip(),
        }

    @staticmethod
    def _required_argument(
        arguments: dict[str, Any],
        name: str,
    ) -> str:
        value = arguments.get(
            name
        )

        if value is None:
            raise ValueError(
                "O argumento obrigatório "
                f"'{name}' não foi informado."
            )

        text = str(
            value
        ).strip()

        if not text:
            raise ValueError(
                "O argumento obrigatório "
                f"'{name}' está vazio."
            )

        return text

    @staticmethod
    def _optional_argument(
        arguments: dict[str, Any],
        name: str,
    ) -> str | None:
        value = arguments.get(
            name
        )

        if value is None:
            return None

        text = str(
            value
        ).strip()

        return text or None

    @staticmethod
    def _optional_integer(
        arguments: dict[str, Any],
        name: str,
    ) -> int | None:
        value = arguments.get(
            name
        )

        if value is None:
            return None

        if isinstance(
            value,
            bool,
        ):
            raise ValueError(
                f"O argumento '{name}' "
                "deve ser um número inteiro."
            )

        try:
            integer_value = int(
                value
            )

        except (
            TypeError,
            ValueError,
        ) as error:
            raise ValueError(
                f"O argumento '{name}' "
                "deve ser um número inteiro."
            ) from error

        return integer_value

    @staticmethod
    def _optional_float(
        arguments: dict[str, Any],
        name: str,
    ) -> float | None:
        value = arguments.get(
            name
        )

        if value is None:
            return None

        if isinstance(
            value,
            bool,
        ):
            raise ValueError(
                f"O argumento '{name}' "
                "deve ser numérico."
            )

        try:
            numeric_value = float(
                value
            )

        except (
            TypeError,
            ValueError,
        ) as error:
            raise ValueError(
                f"O argumento '{name}' "
                "deve ser numérico."
            ) from error

        return numeric_value

    @staticmethod
    def _optional_boolean(
        arguments: dict[str, Any],
        name: str,
    ) -> bool | None:
        value = arguments.get(
            name
        )

        if value is None:
            return None

        if isinstance(value, bool):
            return value

        if isinstance(value, int) and value in {
            0,
            1,
        }:
            return bool(value)

        if isinstance(value, str):
            normalized = value.strip().casefold()

            if normalized in {
                "1",
                "true",
                "sim",
                "yes",
            }:
                return True

            if normalized in {
                "0",
                "false",
                "não",
                "nao",
                "no",
            }:
                return False

        raise ValueError(
            f"O argumento '{name}' deve ser booleano."
        )

    @staticmethod
    def _optional_string_list(
        arguments: dict[str, Any],
        name: str,
    ) -> list[str] | None:
        value = arguments.get(
            name
        )

        if value is None:
            return None

        if isinstance(
            value,
            str,
        ):
            text = value.strip()

            return (
                [text]
                if text
                else None
            )

        if not isinstance(
            value,
            list,
        ):
            raise ValueError(
                f"O argumento '{name}' "
                "deve ser uma lista."
            )

        result = [
            str(item).strip()
            for item in value
            if str(item).strip()
        ]

        return result or None

    @staticmethod
    def _preview(
        value: str,
        limit: int = 1000,
    ) -> str:
        value = value.strip()

        if len(value) <= limit:
            return value

        return (
            value[:limit]
            + "\n... [conteúdo reduzido]"
        )

    @staticmethod
    def _spoken_application_name(
        application: str,
    ) -> str:
        normalized = " ".join(
            application.strip().casefold().split()
        )
        names = {
            "bloco de notas": "o Bloco de Notas",
            "calculadora": "a Calculadora",
            "chrome": "o Chrome",
            "discord": "o Discord",
            "edge": "o Edge",
            "excel": "o Excel",
            "explorador": "o Explorador de Arquivos",
            "firefox": "o Firefox",
            "google chrome": "o Chrome",
            "notepad": "o Bloco de Notas",
            "powerpoint": "o PowerPoint",
            "spotify": "o Spotify",
            "steam": "a Steam",
            "telegram": "o Telegram",
            "teams": "o Teams",
            "visual studio code": "o Visual Studio Code",
            "vs code": "o Visual Studio Code",
            "vscode": "o Visual Studio Code",
            "whatsapp": "o WhatsApp",
            "word": "o Word",
        }
        return names.get(
            normalized,
            application.strip(),
        )

    @staticmethod
    def _spoken_site_name(
        destination: str,
    ) -> str:
        normalized = destination.strip().casefold()
        sites = (
            ("youtube", "o YouTube"),
            ("google", "o Google"),
            ("github", "o GitHub"),
            ("chatgpt", "o ChatGPT"),
            ("instagram", "o Instagram"),
            ("facebook", "o Facebook"),
            ("netflix", "a Netflix"),
            ("spotify", "o Spotify"),
            ("whatsapp", "o WhatsApp"),
            ("discord", "o Discord"),
            ("twitch", "a Twitch"),
            ("reddit", "o Reddit"),
        )
        for marker, name in sites:
            if marker in normalized:
                return name
        return "o endereço solicitado"

    @staticmethod
    def _terminal_application_name(
        command: str,
    ) -> str | None:
        normalized = " ".join(
            command.strip().casefold().split()
        )
        if (
            "start-process" in normalized
            and "$env:comspec" in normalized
        ):
            return "o CMD"
        if (
            "start-process" in normalized
            and (
                "powershell.exe" in normalized
                or "pwsh.exe" in normalized
            )
        ):
            return "o PowerShell"
        return None

    def _clear_pending_action(
        self,
    ) -> None:
        self.pending_action = None
        self.pending_reason = None

    def _set_pending_action(
        self,
        action: str,
        arguments: dict[str, Any],
        reason: str,
    ) -> str:
        pending_arguments = dict(
            arguments
        )

        approved_hash_text = ""

        if action == "run_command":
            target = self._required_argument(
                pending_arguments,
                "command",
            )

            terminal_name = self._terminal_application_name(
                target
            )
            if terminal_name is not None:
                self.pending_action = {
                    "action": action,
                    "arguments": pending_arguments,
                }
                self.pending_reason = reason
                return (
                    f"Posso abrir {terminal_name}? "
                    "Diga que autoriza para continuar "
                    "ou que deseja cancelar."
                )

            label = "Comando"

        elif action == "run_python_file":
            target = self._required_argument(
                pending_arguments,
                "file_path",
            )

            syntax_result = (
                self.python_runner.check_syntax(
                    target
                )
            )

            if (
                not syntax_result.completed
                or syntax_result.policy_report is None
            ):
                error_text = (
                    syntax_result.stderr.strip()
                    or "A análise de segurança não foi concluída."
                )

                raise PythonRunnerError(
                    "O arquivo Python não pôde ser aprovado "
                    "para execução.\n"
                    f"Motivo: {error_text}"
                )

            approved_hash = (
                syntax_result
                .policy_report
                .source_hash
            )

            pending_arguments[
                "expected_source_hash"
            ] = approved_hash

            approved_hash_text = (
                "\nSHA-256 aprovado: "
                f"{approved_hash}"
            )

            label = "Arquivo Python"

        elif action == "run_python_code":
            target = self._preview(
                self._required_argument(
                    pending_arguments,
                    "code",
                )
            )

            label = "Código Python"

        elif action == "rag_remove_source":
            target = self._required_argument(
                pending_arguments,
                "file_path",
            )

            label = (
                "Documento que será removido "
                "do índice"
            )

        elif action == "rag_clear_index":
            target = (
                "Todos os documentos e trechos "
                "do banco vetorial"
            )

            label = "Índice RAG"

        elif action == "memory_forget":
            target = self._required_argument(
                pending_arguments,
                "query",
            )
            label = "Memória pessoal que será esquecida"

        elif action == "memory_clear":
            target = (
                "Todas as memórias pessoais "
                "de longo prazo"
            )
            label = "Memória pessoal"

        elif action == "process_terminate":
            process_id = self._optional_integer(
                pending_arguments,
                "process_id",
            )

            if process_id is None:
                raise ValueError(
                    "O argumento obrigatório 'process_id' "
                    "não foi informado."
                )

            force = (
                self._optional_boolean(
                    pending_arguments,
                    "force",
                )
                or False
            )

            try:
                self.processes.terminate_process(
                    process_id,
                    confirmed=False,
                    force=force,
                )

            except ProcessConfirmationRequired as error:
                pending_arguments["process_id"] = (
                    error.process_id
                )
                pending_arguments["expected_create_time"] = (
                    error.expected_create_time
                )
                pending_arguments["force"] = force
                target = (
                    f"{error.process_name} "
                    f"(PID {error.process_id})"
                )
                label = (
                    "Processo que será encerrado à força"
                    if force
                    else "Processo que será encerrado"
                )

            else:
                raise ProcessError(
                    "O processo não solicitou confirmação."
                )

        else:
            target = str(
                pending_arguments
            )

            label = "Ação"

        self.pending_action = {
            "action": action,
            "arguments": pending_arguments,
        }

        self.pending_reason = reason

        return (
            "Esta ação exige confirmação.\n\n"
            f"{label}: {target}"
            f"{approved_hash_text}\n"
            f"Motivo: {reason}\n\n"
            "Digite AUTORIZAR para executar ou "
            "CANCELAR para desistir."
        )

    def _execute_confirmed_pending_action(
        self,
    ) -> str:
        if self.pending_action is None:
            raise ValueError(
                "Não existe ação pendente."
            )

        pending = self.pending_action

        action = str(
            pending["action"]
        )

        arguments = dict(
            pending["arguments"]
        )

        self._clear_pending_action()

        if action == "run_command":
            command = self._required_argument(
                arguments,
                "command",
            )

            result = self.run_command(
                command,
                confirmed=True,
            )

            terminal_name = self._terminal_application_name(
                command
            )
            if terminal_name is not None:
                return f"Abri {terminal_name}."

            return (
                "Resultado da ação autorizada:\n\n"
                f"{result}"
            )

        if action == "run_python_file":
            file_path = self._required_argument(
                arguments,
                "file_path",
            )

            expected_source_hash = (
                self._required_argument(
                    arguments,
                    "expected_source_hash",
                )
            )

            python_arguments = (
                self._optional_string_list(
                    arguments,
                    "arguments",
                )
            )

            working_directory = (
                self._optional_argument(
                    arguments,
                    "working_directory",
                )
            )

            result = self.run_python_file(
                file_path,
                expected_source_hash=(
                    expected_source_hash
                ),
                arguments=python_arguments,
                working_directory=(
                    working_directory
                ),
            )

            return (
                "Resultado do arquivo Python "
                "autorizado:\n\n"
                f"{result}"
            )

        if action == "run_python_code":
            code = self._required_argument(
                arguments,
                "code",
            )

            working_directory = (
                self._optional_argument(
                    arguments,
                    "working_directory",
                )
            )

            result = self.run_python_code(
                code,
                working_directory=(
                    working_directory
                ),
            )

            return (
                "Resultado do código Python "
                "autorizado:\n\n"
                f"{result}"
            )

        if action == "rag_remove_source":
            file_path = self._required_argument(
                arguments,
                "file_path",
            )

            result = self.rag_remove_source(
                file_path
            )

            return (
                "Resultado da remoção autorizada:\n\n"
                f"{result}"
            )

        if action == "rag_clear_index":
            result = self.rag_clear_index()

            return (
                "Resultado da limpeza autorizada:\n\n"
                f"{result}"
            )

        if action == "memory_forget":
            query = self._required_argument(
                arguments,
                "query",
            )
            result = self.forget_memory(
                query
            )
            return (
                "Resultado do esquecimento autorizado:\n\n"
                f"{result}"
            )

        if action == "memory_clear":
            result = self.clear_long_term_memory()
            return (
                "Resultado da limpeza autorizada:\n\n"
                f"{result}"
            )

        if action == "process_terminate":
            process_id = self._optional_integer(
                arguments,
                "process_id",
            )

            if process_id is None:
                raise ValueError(
                    "O argumento obrigatório 'process_id' "
                    "não foi informado."
                )

            expected_create_time = self._optional_float(
                arguments,
                "expected_create_time",
            )

            if expected_create_time is None:
                raise ValueError(
                    "A identidade aprovada do processo "
                    "não foi registrada."
                )

            force = (
                self._optional_boolean(
                    arguments,
                    "force",
                )
                or False
            )

            result = self.terminate_process(
                process_id,
                confirmed=True,
                force=force,
                expected_create_time=expected_create_time,
            )

            return (
                "Resultado do encerramento autorizado:\n\n"
                f"{result}"
            )

        raise ValueError(
            "A ação pendente "
            f"'{action}' não é reconhecida."
        )

    def _handle_pending_action(
        self,
        user_message: str,
    ) -> str | None:
        if self.pending_action is None:
            return None

        normalized = (
            user_message
            .strip()
            .casefold()
        )

        if normalized == "autorizar":
            try:
                response = (
                    self
                    ._execute_confirmed_pending_action()
                )

            except (
                PythonRunnerError,
                TerminalError,
                RAGAgentError,
                ProcessError,
                OSError,
                ValueError,
            ) as error:
                self._clear_pending_action()

                response = (
                    "Não foi possível executar "
                    "a ação autorizada.\n"
                    f"Motivo: {error}"
                )

            self._remember_exchange(
                user_message,
                response,
            )

            return response

        if normalized in {
            "cancelar",
            "cancela",
            "não",
            "nao",
        }:
            self._clear_pending_action()

            response = (
                "Ação cancelada. "
                "Nenhuma execução foi iniciada."
            )

            self._remember_exchange(
                user_message,
                response,
            )

            return response

        return (
            "Existe uma ação aguardando confirmação.\n\n"
            f"Motivo: {self.pending_reason}\n\n"
            "Digite AUTORIZAR para executar ou "
            "CANCELAR para desistir."
        )

    def _execute_plan(
        self,
        plan: dict[str, Any],
    ) -> str:
        action = plan["action"]
        arguments = plan["arguments"]

        if action == "list_directory":
            path = self._required_argument(
                arguments,
                "path",
            )

            return (
                "Conteúdo da pasta:\n\n"
                f"{self.list_directory(path)}"
            )

        if action == "read_file":
            path = self._required_argument(
                arguments,
                "path",
            )

            return (
                "Conteúdo do arquivo:\n\n"
                f"{self.read_file(path)}"
            )

        if action == "scan_file":
            path = self._required_argument(
                arguments,
                "path",
            )

            return (
                "Análise heurística:\n\n"
                f"{self.scan_file(path)}"
            )

        if action == "defender_scan":
            path = self._required_argument(
                arguments,
                "path",
            )

            return (
                "Microsoft Defender:\n\n"
                f"{self.defender_scan(path)}"
            )

        if action == "full_security_scan":
            path = self._required_argument(
                arguments,
                "path",
            )

            return (
                "Verificação completa "
                "de segurança:\n\n"
                f"{self.full_security_scan(path)}"
            )

        if action == "open_application":
            application = self._required_argument(
                arguments,
                "application",
            )

            argument = self._optional_argument(
                arguments,
                "argument",
            )

            result = self.open_application(
                application,
                argument=argument,
            )

            del result
            return (
                f"Abri "
                f"{self._spoken_application_name(application)}."
            )

        if action == "open_site":
            destination = self._required_argument(
                arguments,
                "destination",
            )

            result = self.open_site(destination)
            del result
            return (
                f"Abri "
                f"{self._spoken_site_name(destination)} "
                "no navegador."
            )

        if action == "web_search":
            query = self._required_argument(
                arguments,
                "query",
            )

            engine = (
                self._optional_argument(
                    arguments,
                    "engine",
                )
                or "google"
            )

            result = self.web_search(
                query,
                engine=engine,
            )
            del result
            return (
                f"Pesquisei por “{query}” "
                f"no {engine.title()}."
            )

        if action == "check_python_syntax":
            file_path = self._required_argument(
                arguments,
                "file_path",
            )

            return (
                "Verificação de sintaxe Python:\n\n"
                f"{self.check_python_syntax(file_path)}"
            )

        if action == "run_python_file":
            return self._set_pending_action(
                action,
                arguments,
                (
                    "Arquivos Python podem ler, "
                    "alterar ou apagar dados. "
                    "A execução exige "
                    "confirmação explícita."
                ),
            )

        if action == "run_python_code":
            return self._set_pending_action(
                action,
                arguments,
                (
                    "Código Python pode acessar "
                    "arquivos e processos. "
                    "A execução exige "
                    "confirmação explícita."
                ),
            )

        if action == "run_command":
            command = self._required_argument(
                arguments,
                "command",
            )

            try:
                result = self.run_command(
                    command,
                    confirmed=False,
                )

                return (
                    "Resultado da ação:\n\n"
                    f"{result}"
                )

            except (
                TerminalConfirmationRequired
            ) as error:
                return self._set_pending_action(
                    "run_command",
                    {
                        "command": error.command,
                    },
                    error.reason,
                )

            except (
                TerminalPermissionError
            ) as error:
                return (
                    f"Comando bloqueado: {error}"
                )

        if action == "rag_status":
            return (
                "Status do sistema documental:\n\n"
                f"{self.rag_status()}"
            )

        if action == "rag_index_file":
            file_path = self._required_argument(
                arguments,
                "file_path",
            )

            return (
                "Resultado da indexação:\n\n"
                f"{self.rag_index_file(file_path)}"
            )

        if action == "rag_index_directory":
            directory_path = (
                self._required_argument(
                    arguments,
                    "directory_path",
                )
            )

            return (
                "Resultado da indexação da pasta:\n\n"
                f"{self.rag_index_directory(directory_path)}"
            )

        if action == "rag_search":
            query = self._required_argument(
                arguments,
                "query",
            )

            top_k = self._optional_integer(
                arguments,
                "top_k",
            )

            minimum_score = (
                self._optional_float(
                    arguments,
                    "minimum_score",
                )
            )

            return (
                "Pesquisa nos documentos:\n\n"
                f"{self.rag_search(
                    query,
                    top_k=top_k,
                    minimum_score=minimum_score,
                )}"
            )

        if action == "rag_answer":
            question = self._required_argument(
                arguments,
                "question",
            )

            top_k = self._optional_integer(
                arguments,
                "top_k",
            )

            minimum_score = (
                self._optional_float(
                    arguments,
                    "minimum_score",
                )
            )

            return (
                "Resposta baseada nos documentos:\n\n"
                f"{self.rag_answer(
                    question,
                    top_k=top_k,
                    minimum_score=minimum_score,
                )}"
            )

        if action == "rag_list_sources":
            return (
                "Documentos indexados:\n\n"
                f"{self.rag_list_sources()}"
            )

        if action == "rag_remove_source":
            return self._set_pending_action(
                action,
                arguments,
                (
                    "A operação removerá do banco vetorial "
                    "os trechos associados ao documento. "
                    "O arquivo original não será apagado."
                ),
            )

        if action == "rag_clear_index":
            return self._set_pending_action(
                action,
                arguments,
                (
                    "A operação removerá todos os documentos "
                    "e trechos do banco vetorial. "
                    "Os arquivos originais não serão apagados."
                ),
            )

        if action == "core_status":
            return self.core_status()

        if action == "plan_task":
            request = self._required_argument(
                arguments,
                "request",
            )
            return self.plan_task(
                request
            )

        if action == "task_status":
            task_id = self._required_argument(
                arguments,
                "task_id",
            )
            return self.task_status(
                task_id
            )

        if action == "task_execute":
            task_id = self._required_argument(
                arguments,
                "task_id",
            )
            until_blocked = bool(
                arguments.get(
                    "until_blocked",
                    True,
                )
            )
            return self.execute_task(
                task_id,
                until_blocked=until_blocked,
            )

        if action == "task_approve":
            task_id = self._required_argument(
                arguments,
                "task_id",
            )
            return self.approve_task(
                task_id
            )

        if action == "task_deny":
            task_id = self._required_argument(
                arguments,
                "task_id",
            )
            reason = (
                self._optional_argument(
                    arguments,
                    "reason",
                )
                or "Ação não autorizada pelo usuário."
            )
            return self.deny_task(
                task_id,
                reason=reason,
            )

        if action == "task_pause":
            task_id = self._required_argument(
                arguments,
                "task_id",
            )
            return self.pause_task(
                task_id
            )

        if action == "task_resume":
            task_id = self._required_argument(
                arguments,
                "task_id",
            )
            return self.resume_task(
                task_id
            )

        if action == "task_cancel":
            task_id = self._required_argument(
                arguments,
                "task_id",
            )
            reason = (
                self._optional_argument(
                    arguments,
                    "reason",
                )
                or "Tarefa cancelada pelo usuário."
            )
            return self.cancel_task(
                task_id,
                reason=reason,
            )

        if action == "task_recover":
            task_id = self._required_argument(
                arguments,
                "task_id",
            )
            return self.recover_task(
                task_id
            )

        if action == "task_list":
            return self.list_tasks()

        if action == "process_status":
            return self.process_status()

        if action == "process_list":
            descending_value = self._optional_boolean(
                arguments,
                "descending",
            )
            return self.list_processes(
                query=self._optional_argument(
                    arguments,
                    "query",
                ),
                sort_by=(
                    self._optional_argument(
                        arguments,
                        "sort_by",
                    )
                    or "memory"
                ),
                descending=(
                    True
                    if descending_value is None
                    else descending_value
                ),
                limit=(
                    self._optional_integer(
                        arguments,
                        "limit",
                    )
                    or 20
                ),
            )

        if action == "process_info":
            process_id = self._optional_integer(
                arguments,
                "process_id",
            )

            if process_id is None:
                raise ValueError(
                    "O argumento obrigatório 'process_id' "
                    "não foi informado."
                )

            return self.process_information(
                process_id
            )

        if action == "process_monitor":
            process_id = self._optional_integer(
                arguments,
                "process_id",
            )

            if process_id is None:
                raise ValueError(
                    "O argumento obrigatório 'process_id' "
                    "não foi informado."
                )

            return self.monitor_process(
                process_id,
                duration_seconds=(
                    self._optional_float(
                        arguments,
                        "duration_seconds",
                    )
                    or 5.0
                ),
                interval_seconds=(
                    self._optional_float(
                        arguments,
                        "interval_seconds",
                    )
                    or 1.0
                ),
            )

        if action == "process_terminate":
            return self._set_pending_action(
                action,
                arguments,
                (
                    "Encerrar um processo pode causar perda "
                    "de dados e sempre exige autorização explícita."
                ),
            )

        if action == "mode_status":
            force_check = (
                self._optional_boolean(
                    arguments,
                    "force_check",
                )
                or False
            )
            return self.mode_status(
                force_check=force_check
            )

        if action == "mode_set":
            preference = self._required_argument(
                arguments,
                "preference",
            )
            return self.set_operation_mode(
                preference
            )

        if action == "privacy_check":
            text = self._required_argument(
                arguments,
                "text",
            )
            online_action = (
                self._optional_argument(
                    arguments,
                    "online_action",
                )
                or OnlineAction.GENERIC_NETWORK.value
            )
            confirmed_online = (
                self._optional_boolean(
                    arguments,
                    "confirmed_online",
                )
                or False
            )
            return self.privacy_check(
                text,
                online_action=online_action,
                confirmed_online=confirmed_online,
            )

        if action == "agents_status":
            return self.agents_status()

        if action == "live_assistance":
            operation = self._required_argument(
                arguments,
                "operation",
            ).casefold()

            if operation == "start":
                objective = self._required_argument(
                    arguments,
                    "objective",
                )
                return self.start_live_assistance(
                    objective,
                    title=self._optional_argument(
                        arguments,
                        "title",
                    ),
                    initial_context=self._optional_argument(
                        arguments,
                        "message",
                    ),
                )

            if operation == "list":
                return self.list_live_assistance_sessions()

            session_id = self._required_argument(
                arguments,
                "session_id",
            )

            if operation == "update":
                return self.update_live_assistance(
                    session_id,
                    self._required_argument(
                        arguments,
                        "message",
                    ),
                )

            if operation == "status":
                return self.live_assistance_session_status(
                    session_id
                )

            if operation == "note":
                return self.add_live_assistance_note(
                    session_id,
                    self._required_argument(
                        arguments,
                        "message",
                    ),
                )

            if operation == "pause":
                return self.pause_live_assistance(
                    session_id,
                    reason=self._optional_argument(
                        arguments,
                        "reason",
                    ),
                )

            if operation == "resume":
                return self.resume_live_assistance(
                    session_id
                )

            if operation == "complete":
                return self.complete_live_assistance(
                    session_id,
                    final_note=self._optional_argument(
                        arguments,
                        "message",
                    ),
                )

            if operation == "cancel":
                return self.cancel_live_assistance(
                    session_id,
                    reason=(
                        self._optional_argument(
                            arguments,
                            "reason",
                        )
                        or "Sessão cancelada pelo usuário."
                    ),
                )

            if operation == "summary":
                return self.live_assistance_summary(
                    session_id
                )

            raise ValueError(
                "Operação de assistência ao vivo inválida."
            )

        if action == "memory_status":
            return self.memory_status()

        if action == "memory_list":
            limit = (
                self._optional_integer(
                    arguments,
                    "limit",
                )
                or 20
            )
            return self.list_long_term_memories(
                limit=limit
            )

        if action == "memory_search":
            query = self._required_argument(
                arguments,
                "query",
            )
            limit = (
                self._optional_integer(
                    arguments,
                    "limit",
                )
                or 8
            )
            return self.search_memory(
                query,
                limit=limit,
            )

        if action == "memory_remember":
            key = self._required_argument(
                arguments,
                "key",
            )
            value = self._required_argument(
                arguments,
                "value",
            )
            kind = (
                self._optional_argument(
                    arguments,
                    "kind",
                )
                or MemoryKind.FACT.value
            )
            return self.remember_memory(
                key,
                value,
                kind=kind,
            )

        if action == "memory_forget":
            return self._set_pending_action(
                action,
                arguments,
                (
                    "Esquecer memórias altera permanentemente "
                    "o contexto pessoal do Alfred."
                ),
            )

        if action == "memory_clear":
            return self._set_pending_action(
                action,
                arguments,
                (
                    "Esta operação esquecerá todas as memórias "
                    "pessoais de longo prazo."
                ),
            )

        raise ValueError(
            f"A ação '{action}' "
            "não pôde ser executada."
        )

    def ask(
        self,
        user_message: str,
    ) -> str:
        user_message = (
            user_message.strip()
        )

        if not user_message:
            raise ValueError(
                "A mensagem não pode estar vazia."
            )

        normalized_message = (
            user_message.casefold()
        )

        if (
            normalized_message
            in {
                "autorizar",
                "cancelar",
                "cancela",
                "não",
                "nao",
            }
            and self.pending_action is None
        ):
            return (
                "Não existe nenhuma ação "
                "aguardando confirmação."
            )

        pending_response = (
            self._handle_pending_action(
                user_message
            )
        )

        if pending_response is not None:
            return pending_response

        if not self._looks_like_tool_request(
            user_message
        ):
            return self._chat(
                user_message
            )

        try:
            plan = self._plan_action(
                user_message
            )

        except (
            ValueError,
            json.JSONDecodeError,
        ):
            return self._chat(
                user_message
            )

        if plan["action"] == "chat":
            return self._chat(
                user_message
            )

        try:
            assistant_message = (
                self._execute_plan(
                    plan
                )
            )

        except (
            ApplicationError,
            AutomationAgentError,
            BrowserError,
            CodingAgentError,
            DataAgentError,
            FileAgentError,
            PermissionManagerError,
            PlanningError,
            ProgrammingAgentError,
            PythonRunnerError,
            RAGAgentError,
            ProcessError,
            RecoveryError,
            SecurityAgentError,
            TaskExecutorError,
            TaskStateError,
            TaskStoreError,
            ToolManagerError,
            WebAgentError,
            CoreRuntimeError,
            FileNotFoundError,
            PermissionError,
            IsADirectoryError,
            LiveAssistanceAgentError,
            OperationModeError,
            NotADirectoryError,
            ValueError,
            TerminalError,
            OSError,
        ) as error:
            assistant_message = (
                "Não foi possível concluir a ação.\n"
                f"Motivo: {error}"
            )

        self._remember_exchange(
            user_message,
            assistant_message,
            learn_from_user=(
                plan["action"] != "memory_remember"
            ),
        )

        return assistant_message

    def list_directory(
        self,
        path: str,
    ) -> str:
        return self.filesystem.list_directory(
            path
        )

    def read_file(
        self,
        path: str,
    ) -> str:
        return self.filesystem.read_text_file(
            path
        )

    def scan_file(
        self,
        path: str,
    ) -> str:
        result = self.security_scanner.scan(
            path
        )

        return result.format_report()

    def defender_scan(
        self,
        path: str,
    ) -> str:
        result = self.defender_scanner.scan(
            path
        )

        return result.format_report()

    def full_security_scan(
        self,
        path: str,
    ) -> str:
        heuristic_result = (
            self.security_scanner.scan(
                path
            )
        )

        defender_result = (
            self.defender_scanner.scan(
                path
            )
        )

        return (
            "=== ANÁLISE HEURÍSTICA LOCAL ===\n\n"
            f"{heuristic_result.format_report()}\n\n"
            "=== MICROSOFT DEFENDER ===\n\n"
            f"{defender_result.format_report()}\n\n"
            "=== CONCLUSÃO ===\n\n"
            "A análise heurística procura sinais suspeitos, "
            "enquanto o Microsoft Defender procura ameaças "
            "conhecidas. Um alerta heurístico isolado não "
            "confirma que o arquivo seja malicioso."
        )

    def open_application(
        self,
        application: str,
        *,
        argument: str | None = None,
    ) -> str:
        result = self.applications.open(
            application,
            argument=argument,
        )

        return result.format_report()

    def process_status(
        self,
    ) -> str:
        return self.processes.status()

    def list_processes(
        self,
        *,
        query: str | None = None,
        sort_by: str = "memory",
        descending: bool = True,
        limit: int = 20,
        sample_seconds: float = 0.15,
    ) -> str:
        result = self.processes.list_processes(
            query=query,
            sort_by=sort_by,
            descending=descending,
            limit=limit,
            sample_seconds=sample_seconds,
        )
        return result.format_report()

    def process_information(
        self,
        process_id: int,
        *,
        sample_seconds: float = 0.15,
    ) -> str:
        result = self.processes.process_information(
            process_id,
            sample_seconds=sample_seconds,
        )
        return result.format_report()

    def monitor_process(
        self,
        process_id: int,
        *,
        duration_seconds: float = 5.0,
        interval_seconds: float = 1.0,
    ) -> str:
        result = self.processes.monitor_process(
            process_id,
            duration_seconds=duration_seconds,
            interval_seconds=interval_seconds,
        )
        return result.format_report()

    def terminate_process(
        self,
        process_id: int,
        *,
        confirmed: bool = False,
        force: bool = False,
        expected_create_time: float | None = None,
    ) -> str:
        result = self.processes.terminate_process(
            process_id,
            confirmed=confirmed,
            force=force,
            expected_create_time=expected_create_time,
        )
        return result.format_report()

    @staticmethod
    def _require_online_decision(
        decision: Any,
    ) -> None:
        if decision.online_allowed:
            return

        details = "; ".join(
            decision.reasons
            or decision.privacy.reasons
            or ("A operação online não foi autorizada.",)
        )
        raise OperationModeError(
            details
        )

    def open_site(
        self,
        destination: str,
        *,
        confirmed_online: bool = False,
    ) -> str:
        decision = self.mode_manager.decide(
            destination,
            action=OnlineAction.OPEN_PUBLIC_SITE,
            context=PrivacyContext(
                user_confirmed_online=confirmed_online,
                source="open_site",
            ),
            force_connectivity_check=False,
        )
        self._require_online_decision(
            decision
        )

        result = self.browser.open_site(
            destination
        )

        return result.format_report()

    def web_search(
        self,
        query: str,
        *,
        engine: str = "google",
        confirmed_online: bool = False,
    ) -> str:
        decision = self.mode_manager.decide(
            query,
            action=OnlineAction.PUBLIC_SEARCH,
            context=PrivacyContext(
                user_confirmed_online=confirmed_online,
                source="web_search",
            ),
            force_connectivity_check=False,
        )
        self._require_online_decision(
            decision
        )

        result = self.browser.search(
            query,
            engine=engine,
        )

        return result.format_report()

    def check_python_syntax(
        self,
        file_path: str,
    ) -> str:
        result = (
            self.python_runner.check_syntax(
                file_path
            )
        )

        return result.format_report()

    def run_python_file(
        self,
        file_path: str,
        *,
        expected_source_hash: str | None = None,
        arguments: list[str] | None = None,
        working_directory: str | None = None,
    ) -> str:
        if expected_source_hash is None:
            raise PythonRunnerError(
                "A execução exige o SHA-256 aprovado "
                "durante a confirmação do usuário."
            )

        result = self.python_runner.run_file(
            file_path,
            expected_source_hash=(
                expected_source_hash
            ),
            arguments=arguments,
            working_directory=working_directory,
        )

        return result.format_report()

    def run_python_code(
        self,
        code: str,
        *,
        working_directory: str | None = None,
    ) -> str:
        result = self.python_runner.run_code(
            code,
            working_directory=working_directory,
        )

        return result.format_report()

    def run_command(
        self,
        command: str,
        *,
        confirmed: bool = False,
        working_directory: str | None = None,
    ) -> str:
        result = self.terminal.run(
            command,
            confirmed=confirmed,
            working_directory=working_directory,
        )

        return result.format_report()

    def rag_status(
        self,
    ) -> str:
        return self.rag_agent.status()

    def rag_index_file(
        self,
        file_path: str,
    ) -> str:
        return self.rag_agent.index_file(
            file_path
        )

    def rag_index_directory(
        self,
        directory_path: str,
    ) -> str:
        return self.rag_agent.index_directory(
            directory_path
        )

    def rag_search(
        self,
        query: str,
        *,
        top_k: int | None = None,
        minimum_score: float | None = None,
    ) -> str:
        return self.rag_agent.search(
            query,
            top_k=top_k,
            minimum_score=minimum_score,
        )

    def rag_answer(
        self,
        question: str,
        *,
        top_k: int | None = None,
        minimum_score: float | None = None,
    ) -> str:
        result = (
            self.rag_agent.answer_question(
                question,
                chat_provider=self.rag_llm,
                top_k=top_k,
                minimum_score=minimum_score,
            )
        )

        return result.format_report()

    def rag_list_sources(
        self,
    ) -> str:
        return self.rag_agent.list_sources()

    def rag_remove_source(
        self,
        file_path: str,
    ) -> str:
        return self.rag_agent.remove_source(
            file_path
        )

    def rag_clear_index(
        self,
    ) -> str:
        return self.rag_agent.clear_index()

    def core_status(self) -> str:
        return self.core_runtime.status_report()

    def agents_status(self) -> str:
        return (
            "=== AGENTE DE AUTOMAÇÃO ===\n"
            f"{self.automation_agent.status()}\n\n"
            "=== ASSISTÊNCIA AO VIVO ===\n"
            f"{self.live_assistance_agent.status()}"
        )

    def plan_task(
        self,
        user_request: str,
        *,
        context: str | None = None,
    ) -> str:
        return self.automation_agent.create_task(
            user_request,
            context=context,
            execute_until_blocked=False,
        ).format_report()

    def task_status(self, task_id: str) -> str:
        return self.automation_agent.task_status(
            task_id
        ).format_report()

    def execute_task(
        self,
        task_id: str,
        *,
        until_blocked: bool = True,
    ) -> str:
        return self.automation_agent.execute_task(
            task_id,
            until_blocked=until_blocked,
        ).format_report()

    def approve_task(self, task_id: str) -> str:
        return self.automation_agent.approve_task(
            task_id
        ).format_report()

    def deny_task(
        self,
        task_id: str,
        *,
        reason: str,
    ) -> str:
        return self.automation_agent.deny_task(
            task_id,
            reason=reason,
        ).format_report()

    def pause_task(self, task_id: str) -> str:
        return self.automation_agent.pause_task(
            task_id
        ).format_report()

    def resume_task(self, task_id: str) -> str:
        return self.automation_agent.resume_task(
            task_id
        ).format_report()

    def cancel_task(
        self,
        task_id: str,
        *,
        reason: str,
    ) -> str:
        return self.automation_agent.cancel_task(
            task_id,
            reason=reason,
        ).format_report()

    def recover_task(self, task_id: str) -> str:
        return self.automation_agent.recover_task(
            task_id
        ).format_report()

    def list_tasks(self) -> str:
        return self.automation_agent.list_tasks_report()

    def start_live_assistance(
        self,
        objective: str,
        *,
        title: str | None = None,
        initial_context: str | None = None,
    ) -> str:
        return self.live_assistance_agent.start_session(
            objective,
            title=title,
            initial_context=initial_context,
        ).format_report()

    def update_live_assistance(
        self,
        session_id: str,
        user_update: str,
    ) -> str:
        return self.live_assistance_agent.assist(
            session_id,
            user_update,
        ).format_report()

    def live_assistance_session_status(
        self,
        session_id: str,
    ) -> str:
        return self.live_assistance_agent.get_session(
            session_id
        ).format_report()

    def add_live_assistance_note(
        self,
        session_id: str,
        note: str,
    ) -> str:
        return self.live_assistance_agent.add_note(
            session_id,
            note,
        ).format_report()

    def pause_live_assistance(
        self,
        session_id: str,
        *,
        reason: str | None = None,
    ) -> str:
        return self.live_assistance_agent.pause_session(
            session_id,
            reason=reason,
        ).format_report()

    def resume_live_assistance(
        self,
        session_id: str,
    ) -> str:
        return self.live_assistance_agent.resume_session(
            session_id
        ).format_report()

    def complete_live_assistance(
        self,
        session_id: str,
        *,
        final_note: str | None = None,
    ) -> str:
        return self.live_assistance_agent.complete_session(
            session_id,
            final_note=final_note,
        ).format_report()

    def cancel_live_assistance(
        self,
        session_id: str,
        *,
        reason: str,
    ) -> str:
        return self.live_assistance_agent.cancel_session(
            session_id,
            reason,
        ).format_report()

    def live_assistance_summary(
        self,
        session_id: str,
    ) -> str:
        return self.live_assistance_agent.summary(
            session_id
        )

    def list_live_assistance_sessions(self) -> str:
        sessions = self.live_assistance_agent.list_sessions()

        if not sessions:
            return "Nenhuma sessão de assistência registrada."

        return "\n\n".join(
            session.format_report()
            for session in sessions
        )

    @staticmethod
    def _memory_kind(
        value: str | MemoryKind,
    ) -> MemoryKind:
        try:
            return MemoryKind(
                str(value).strip().casefold()
            )
        except ValueError as error:
            allowed = ", ".join(
                item.value
                for item in MemoryKind
            )
            raise ValueError(
                "Tipo de memória inválido. "
                f"Valores permitidos: {allowed}."
            ) from error

    def remember_memory(
        self,
        key: str,
        value: str,
        *,
        kind: str | MemoryKind = MemoryKind.FACT,
        importance: float = 0.80,
    ) -> str:
        result = self.memory_service.remember(
            key=key,
            value=value,
            kind=self._memory_kind(kind),
            importance=importance,
            confidence=1.0,
            sensitivity=MemorySensitivity.NORMAL,
            source="orchestrator",
            explicit=True,
        )

        if result.memory is None:
            return (
                "Memória não armazenada. "
                f"Motivo: {result.reason}"
            )

        return (
            f"Memória {result.action}: "
            f"{result.memory.key} = {result.memory.value}"
        )

    def search_memory(
        self,
        query: str,
        *,
        limit: int = 8,
    ) -> str:
        if limit < 1 or limit > 100:
            raise ValueError(
                "O limite da busca deve estar entre 1 e 100."
            )

        hits = self.memory_service.search(
            query,
            limit=limit,
        )

        if not hits:
            return "Nenhuma memória pessoal relevante encontrada."

        return "\n".join(
            (
                f"- {hit.memory.key}: {hit.memory.value} "
                f"(tipo={hit.memory.kind.value}; "
                f"relevância={hit.score:.2f})"
            )
            for hit in hits
        )

    def list_long_term_memories(
        self,
        *,
        limit: int = 20,
        status: str | MemoryStatus = MemoryStatus.ACTIVE,
    ) -> str:
        if limit < 1 or limit > 500:
            raise ValueError(
                "O limite da listagem deve estar entre 1 e 500."
            )

        try:
            memory_status = MemoryStatus(
                str(status).strip().casefold()
            )
        except ValueError as error:
            raise ValueError(
                "Status de memória inválido."
            ) from error

        memories = self.memory_service.list_memories(
            status=memory_status,
            limit=limit,
        )

        if not memories:
            return "Nenhuma memória pessoal encontrada."

        return "\n".join(
            (
                f"- {memory.memory_id}: "
                f"{memory.key} = {memory.value} "
                f"(tipo={memory.kind.value}; "
                f"importância={memory.importance:.2f}; "
                f"confiança={memory.confidence:.2f})"
            )
            for memory in memories
        )

    def forget_memory(
        self,
        query: str,
        *,
        hard_delete: bool = False,
    ) -> str:
        forgotten = self.memory_service.forget(
            query,
            hard_delete=hard_delete,
        )

        if not forgotten:
            return "Nenhuma memória correspondente foi encontrada."

        return (
            f"{len(forgotten)} memória(s) esquecida(s)."
        )

    def clear_long_term_memory(
        self,
        *,
        hard_delete: bool = False,
    ) -> str:
        count = self.memory_service.clear(
            hard_delete=hard_delete
        )
        return (
            f"{count} memória(s) pessoal(is) esquecida(s)."
        )

    def memory_status(
        self,
    ) -> str:
        stats = self.memory_service.stats()
        return (
            "Memória pessoal de longo prazo\n"
            f"Banco: {stats['database_path']}\n"
            f"Versão do esquema: {stats['schema_version']}\n"
            f"Total: {stats['total']}\n"
            f"Por status: {stats['by_status']}\n"
            f"Por tipo: {stats['by_kind']}\n"
            f"Por sensibilidade: {stats['by_sensitivity']}\n"
            f"Último erro: {self.last_memory_error or '(nenhum)'}"
        )

    def clear_memory(
        self,
    ) -> None:
        """Apaga somente o histórico recente da conversa."""
        self.context.clear()
        self.store.clear_messages()
        self._clear_pending_action()

    def mode_status_data(
        self,
        *,
        force_check: bool = False,
    ) -> dict[str, Any]:
        status = self.mode_manager.status(
            force_check=force_check
        )
        return status.to_dict()

    def mode_status(
        self,
        *,
        force_check: bool = False,
    ) -> str:
        status = self.mode_manager.status(
            force_check=force_check
        )
        return status.format_report()

    def set_operation_mode(
        self,
        preference: str | ModePreference,
    ) -> str:
        try:
            normalized = ModePreference(
                str(preference).strip().casefold()
            )
        except ValueError as error:
            allowed = ", ".join(
                item.value
                for item in ModePreference
            )
            raise ValueError(
                "Modo inválido. "
                f"Valores permitidos: {allowed}."
            ) from error

        status = self.mode_manager.set_preference(
            normalized
        )
        return status.format_report()

    def privacy_decision_data(
        self,
        text: str,
        *,
        online_action: str | OnlineAction,
        confirmed_online: bool = False,
        contains_file_content: bool = False,
        contains_memory: bool = False,
        contains_personal_data: bool = False,
        force_connectivity_check: bool = False,
    ) -> dict[str, Any]:
        decision = self.mode_manager.decide(
            text,
            action=OnlineAction(online_action),
            context=PrivacyContext(
                contains_file_content=contains_file_content,
                contains_memory=contains_memory,
                contains_personal_data=contains_personal_data,
                user_confirmed_online=confirmed_online,
                source="privacy_check",
            ),
            force_connectivity_check=(
                force_connectivity_check
            ),
        )
        return decision.to_dict()

    def privacy_check(
        self,
        text: str,
        *,
        online_action: str | OnlineAction,
        confirmed_online: bool = False,
        contains_file_content: bool = False,
        contains_memory: bool = False,
        contains_personal_data: bool = False,
        force_connectivity_check: bool = False,
    ) -> str:
        decision = self.mode_manager.decide(
            text,
            action=OnlineAction(online_action),
            context=PrivacyContext(
                contains_file_content=contains_file_content,
                contains_memory=contains_memory,
                contains_personal_data=contains_personal_data,
                user_confirmed_online=confirmed_online,
                source="privacy_check",
            ),
            force_connectivity_check=(
                force_connectivity_check
            ),
        )
        return decision.format_report()

    def llm_status(
        self,
        *,
        force_health: bool = False,
    ) -> str:
        return self.provider_manager.status_report(
            force_health=force_health
        )

    def last_llm_route(
        self,
    ) -> str:
        adapters = (
            self.llm,
            self.planning_llm,
            self.coding_llm,
            self.rag_llm,
        )

        for adapter in adapters:
            if adapter.last_response is not None:
                return (
                    adapter
                    .last_response
                    .route
                    .format_report()
                )

        return "Nenhuma rota de LLM foi executada nesta sessão."

    def close(
        self,
    ) -> None:
        try:
            self.mode_manager.close()

        finally:
            try:
                self.rag_agent.close()

            finally:
                try:
                    self.core_runtime.close()

                finally:
                    try:
                        self.memory_service.close()

                    finally:
                        try:
                            self.store.close()

                        finally:
                            self.provider_manager.close(
                                close_providers=True
                            )
