<div align="center">

◉ Alfred

Assistente pessoal local, modular e controlado pelo usuário

Desenvolvido em Python para conversar, executar tarefas, utilizar ferramentas e preservar contexto com privacidade.



</div>

Sobre o projeto

O Alfred é uma assistente pessoal executada localmente, criada para oferecer uma experiência de IA privada, extensível e integrada ao computador.

O projeto utiliza o Ollama para executar o modelo Qwen3:8B, mantém o histórico em SQLite e organiza suas responsabilidades em módulos independentes: núcleo de orquestração, agentes especializados, ferramentas, memória, RAG, voz, segurança, API e interface desktop.

O objetivo é permitir que o Alfred não apenas responda perguntas, mas também entenda solicitações, escolha a ferramenta adequada, solicite autorização quando necessário e execute tarefas reais com transparência.

O projeto está em desenvolvimento ativo. O núcleo e grande parte do backend já funcionam, enquanto a integração completa da nova interface desktop com a API ainda está sendo finalizada.

Principais recursos

Conversação local usando Qwen3:8B pelo Ollama

Histórico persistente armazenado em SQLite

Arquitetura modular com orquestrador, agentes e ferramentas

Interface desktop para interação com o Alfred

API local para comunicação entre núcleo, serviços e interface

Entrada e resposta por voz

Síntese de voz local com Kokoro

Integração opcional com ElevenLabs

Execução de comandos e códigos Python

Abertura de programas e interação com o sistema

Verificação de sintaxe antes da execução de arquivos Python

Estrutura para pesquisa web e recuperação de informações por RAG

Sistema de permissões e autorizações para ações sensíveis

Tratamento de falhas do modelo, voz e ferramentas

Respostas e regras de operação preparadas para português do Brasil

Estado atual

Componente

Estado

Observação

Núcleo e orquestrador

✅

Processamento central implementado

Ollama + Qwen3:8B

✅

Modelo local padrão

Memória persistente

✅

Histórico salvo em SQLite

Chat desktop

✅

Comunicação textual disponível

Voz local com Kokoro

✅

Usada como opção local e fallback

Integração ElevenLabs

✅

Depende de internet, chave válida e plano compatível

API local

✅

Serviços e rotas principais implementados

Agentes e ferramentas

✅

Estrutura e seleção de agentes implementadas

Interface desktop em Qt

🚧

Integração com a API em andamento

Eventos em tempo real

🚧

WebSocket e atualização completa da interface em evolução

Telas secundárias

🚧

Algumas conexões com o backend ainda serão concluídas

RAG e recursos online

🚧

Estrutura existente, com expansão gradual das capacidades

Como o Alfred funciona

flowchart TD
    U["Usuário"] --> I["Interface ou voz"]
    I --> A["API local"]
    A --> O["AlfredOrchestrator"]
    O --> L["Ollama · Qwen3:8B"]
    O --> M["Memória · SQLite"]
    O --> G["Seleção de agentes"]
    G --> T["Ferramentas"]
    T --> P["Permissões e segurança"]
    P --> R["Resultado"]
    R --> I

O usuário envia uma mensagem por texto ou voz.

A solicitação chega ao núcleo do Alfred.

O orquestrador recupera o contexto necessário e consulta o modelo local.

Quando uma ação é necessária, o Alfred seleciona o agente e a ferramenta adequados.

Operações sensíveis passam pelas regras de segurança e autorização.

O resultado retorna para a interface e pode ser apresentado em texto ou voz.

Arquitetura

local-ai-assistant/
├── app/                  # Inicialização e configurações
├── api/                  # API local, rotas, eventos e serviços
├── core/                 # Orquestrador, contexto e permissões
├── llm/                  # Comunicação com o Ollama e prompts
├── agents/               # Agentes especializados
├── tools/                # Ferramentas de sistema e execução
├── memory/               # Memória e persistência
├── rag/                  # Recuperação de contexto e conhecimento
├── voice/                # Entrada, saída e provedores de voz
├── security/             # Validação e proteção de operações
├── ui/
│   └── desktop/          # Interface desktop
├── data/                 # Bancos SQLite e dados locais
├── tests/                # Testes automatizados
├── main.py               # Ponto de entrada principal
└── requirements.txt      # Dependências Python

Requisitos

Obrigatórios

Windows 10 ou superior

Python 3.12

Ollama instalado

Modelo qwen3:8b

Recomendados

16 GB de RAM

GPU compatível para acelerar a inferência local

Microfone para comandos de voz

Saída de áudio para respostas faladas

Uma GPU dedicada melhora a velocidade, mas a disponibilidade e o desempenho dependem da configuração do Ollama e do hardware utilizado.

Instalação

1. Instale o Python

Baixe o Python 3.12 e marque a opção Add Python to PATH durante a instalação.

Confirme a versão:

py -3.12 --version

2. Instale e prepare o Ollama

Após instalar o Ollama, baixe o modelo utilizado pelo Alfred:

ollama pull qwen3:8b

Confirme se o modelo foi instalado:

ollama list

Se o serviço do Ollama não estiver ativo, execute:

ollama serve

3. Crie o ambiente virtual

Abra o PowerShell na pasta do projeto:

cd C:\Users\alexp\Documents\local-ai-assistant
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1

Se o PowerShell bloquear a ativação, libere scripts somente para a sessão atual:

Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\.venv\Scripts\Activate.ps1

4. Instale as dependências

python -m pip install --upgrade pip
python -m pip install -r requirements.txt

Configuração

O Alfred utiliza as seguintes configurações principais:

Variável

Obrigatória

Valor padrão

Finalidade

ALFRED_MODEL

Não

qwen3:8b

Modelo executado pelo Ollama

ALFRED_OLLAMA_URL

Não

http://localhost:11434/api/chat

Endpoint local do Ollama

ELEVENLABS_API_KEY

Apenas para ElevenLabs

—

Autenticação do provedor de voz

Exemplo de configuração temporária no PowerShell:

$env:ALFRED_MODEL = "qwen3:8b"
$env:ALFRED_OLLAMA_URL = "http://localhost:11434/api/chat"
$env:ELEVENLABS_API_KEY = "SUA_CHAVE_AQUI"

Nunca coloque chaves de API diretamente no código ou envie o arquivo .env para um repositório público.

Execução

Com o ambiente virtual ativo e o Ollama em execução:

python main.py

O arquivo principal inicia a aplicação desktop e conecta os componentes necessários do Alfred.

CLI com voz

A interface de linha de comando integrada à voz disponibiliza:

Comando

Função

/ajuda

Exibe os comandos disponíveis

/voz

Escuta uma fala, envia ao Alfred e reproduz a resposta

/limpar

Apaga o histórico persistente

/sair

Encerra a aplicação

Voz

O sistema de voz foi projetado para trabalhar com provedores diferentes:

Kokoro: síntese local e fallback do Alfred

ElevenLabs: síntese online opcional, com maior variedade de vozes

Para usar o ElevenLabs, é necessário configurar ELEVENLABS_API_KEY. Algumas vozes da biblioteca não podem ser utilizadas pela API em contas gratuitas e exigem um plano pago. Quando essa opção não está disponível, o Alfred pode continuar utilizando o Kokoro localmente.

API local

A API separa a interface do núcleo e prepara o projeto para diferentes clientes. Atualmente, sua estrutura inclui serviços para:

Chat

Saúde da aplicação

Memória

Modos de operação

Processos

Provedores

Tarefas

Eventos e comunicação em tempo real

Essa separação permite evoluir a interface sem reescrever o orquestrador ou os serviços já estabilizados.

Agentes e ferramentas

O Alfred pode encaminhar uma solicitação ao componente mais adequado. Entre as ações já previstas na arquitetura estão:

Abrir aplicações

Executar comandos autorizados

Executar códigos e arquivos Python

Verificar sintaxe Python

Solicitar esclarecimentos antes de agir

Consultar informações por agentes web e RAG

Produzir relatórios de segurança

O modelo não deve declarar que uma ação foi concluída sem receber uma confirmação real da ferramenta responsável.

Memória

O histórico é armazenado localmente em:

data/alfred.db

O orquestrador recupera as mensagens recentes para manter continuidade entre interações. O comando /limpar remove o histórico persistente quando o usuário desejar.

Segurança e privacidade

O modelo principal é executado localmente pelo Ollama

O histórico permanece em banco SQLite no computador

Ações sensíveis passam por regras de permissão

Comandos e ferramentas retornam resultados reais ao orquestrador

O Alfred deve informar riscos e pedir esclarecimentos quando necessário

Chaves e credenciais devem permanecer fora do controle de versão

Recursos online, como ElevenLabs e ferramentas web, enviam somente os dados necessários aos respectivos serviços quando são utilizados.

Limitações atuais

A integração completa entre todas as telas da interface Qt e a API ainda está em andamento

Alguns eventos em tempo real e estados visuais ainda estão sendo conectados

O desempenho do modelo local varia conforme CPU, GPU e memória disponíveis

O ElevenLabs exige internet e pode limitar vozes conforme o plano da conta

Recursos que dependem da web não ficam disponíveis em modo totalmente offline

O Alfred ainda não deve ser tratado como substituto de ferramentas críticas ou supervisão humana

Próximos passos

Finalizar a migração da interface desktop para a API

Concluir eventos em tempo real por WebSocket

Integrar completamente histórico, tarefas, autorizações e configurações

Refinar a experiência de voz contínua e palavra de ativação

Expandir agentes, ferramentas e fontes de RAG

Aumentar a cobertura de testes

Criar instalador e atualização simplificada para Windows

Contribuição

O Alfred é um projeto em evolução. Antes de alterar módulos estáveis, abra uma discussão descrevendo:

O problema observado

A solução proposta

Os módulos afetados

Como a alteração será testada

Mudanças devem preservar a separação entre núcleo, API, agentes, ferramentas e interface.

Autor

Desenvolvido por Alexandre Persi.

GitHub

<div align="center">

Alfred — inteligência local, memória sob controle e ferramentas a serviço do usuário.

</div>
