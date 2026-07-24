from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Protocol, Sequence

import httpx


class EmbeddingError(RuntimeError):
    """Erro ocorrido durante a geração de embeddings."""


class EmbeddingProvider(Protocol):
    """
    Contrato usado pelos componentes do RAG.

    Qualquer provedor compatível precisa oferecer métodos para
    documentos e consultas.
    """

    @property
    def model_name(self) -> str:
        ...

    def embed_documents(
        self,
        texts: Sequence[str],
    ) -> list[list[float]]:
        ...

    def embed_query(
        self,
        text: str,
    ) -> list[float]:
        ...


@dataclass(frozen=True, slots=True)
class EmbeddingConfig:
    """
    Configurações do provedor de embeddings do Ollama.

    base_url:
        Endereço local da API do Ollama.

    model:
        Modelo usado exclusivamente para embeddings.

    timeout_seconds:
        Tempo máximo permitido para cada requisição.

    batch_size:
        Quantidade máxima de textos enviada em uma requisição.

    max_text_chars:
        Limite de caracteres aceito por texto antes do envio.

    truncate:
        Permite que o Ollama reduza entradas que ultrapassem
        o contexto do modelo.

    normalize:
        Normaliza cada vetor para comprimento unitário.

    keep_alive:
        Tempo que o Ollama deve manter o modelo carregado.

    dimensions:
        Dimensão opcional do vetor, quando suportada pelo modelo.

    document_prefix / query_prefix:
        Prefixos opcionais para modelos que distinguem documentos
        de consultas.
    """

    base_url: str = "http://127.0.0.1:11434"
    model: str = "embeddinggemma"
    timeout_seconds: float = 120.0
    batch_size: int = 16
    max_text_chars: int = 20_000
    truncate: bool = True
    normalize: bool = True
    keep_alive: str = "10m"
    dimensions: int | None = None
    document_prefix: str = ""
    query_prefix: str = ""

    def __post_init__(self) -> None:
        if not self.base_url.strip():
            raise EmbeddingError(
                "base_url não pode estar vazio."
            )

        if not self.model.strip():
            raise EmbeddingError(
                "O nome do modelo de embeddings não pode estar vazio."
            )

        if self.timeout_seconds <= 0:
            raise EmbeddingError(
                "timeout_seconds deve ser maior que zero."
            )

        if self.batch_size < 1:
            raise EmbeddingError(
                "batch_size deve ser maior que zero."
            )

        if self.batch_size > 256:
            raise EmbeddingError(
                "batch_size não pode ser maior que 256."
            )

        if self.max_text_chars < 100:
            raise EmbeddingError(
                "max_text_chars deve ser igual ou maior que 100."
            )

        if (
            self.dimensions is not None
            and self.dimensions < 1
        ):
            raise EmbeddingError(
                "dimensions deve ser maior que zero."
            )


@dataclass(frozen=True, slots=True)
class EmbeddingBatch:
    """
    Resultado de uma geração de embeddings em lote.
    """

    model: str
    vectors: list[list[float]]
    dimensions: int
    input_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "dimensions": self.dimensions,
            "input_count": self.input_count,
            "vectors": [
                list(vector)
                for vector in self.vectors
            ],
        }


class OllamaEmbeddingClient:
    """
    Cliente local para geração de embeddings pela API do Ollama.

    O cliente oferece métodos separados para:

    - indexação de documentos;
    - geração de vetor para uma consulta;
    - geração genérica em lote.
    """

    def __init__(
        self,
        config: EmbeddingConfig | None = None,
    ) -> None:
        self.config = config or EmbeddingConfig()

        self._base_url = (
            self.config.base_url.rstrip("/")
        )

        self._client = httpx.Client(
            base_url=self._base_url,
            timeout=httpx.Timeout(
                self.config.timeout_seconds
            ),
            headers={
                "Content-Type": "application/json",
                "Accept": "application/json",
            },
        )

        self._known_dimensions: int | None = None

    @property
    def model_name(self) -> str:
        return self.config.model

    @property
    def known_dimensions(self) -> int | None:
        return self._known_dimensions

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> OllamaEmbeddingClient:
        return self

    def __exit__(
        self,
        exception_type: object,
        exception: object,
        traceback: object,
    ) -> None:
        self.close()

    @staticmethod
    def _normalize_input_text(text: str) -> str:
        if not isinstance(text, str):
            raise EmbeddingError(
                "Cada entrada deve ser uma string."
            )

        normalized = text.replace(
            "\x00",
            "",
        ).strip()

        if not normalized:
            raise EmbeddingError(
                "Não é possível gerar embedding de texto vazio."
            )

        return normalized

    def _prepare_text(
        self,
        text: str,
        *,
        prefix: str = "",
    ) -> str:
        normalized = self._normalize_input_text(
            text
        )

        if len(normalized) > self.config.max_text_chars:
            raise EmbeddingError(
                "O texto ultrapassa o limite local de "
                f"{self.config.max_text_chars} caracteres."
            )

        if prefix:
            normalized = (
                prefix.rstrip()
                + " "
                + normalized
            )

        return normalized

    @staticmethod
    def _normalize_vector(
        vector: Sequence[float],
    ) -> list[float]:
        squared_sum = math.fsum(
            float(value) * float(value)
            for value in vector
        )

        magnitude = math.sqrt(squared_sum)

        if magnitude == 0.0:
            raise EmbeddingError(
                "O provedor retornou um vetor de magnitude zero."
            )

        return [
            float(value) / magnitude
            for value in vector
        ]

    @staticmethod
    def _validate_vector(
        vector: object,
    ) -> list[float]:
        if not isinstance(vector, list):
            raise EmbeddingError(
                "O Ollama retornou um vetor em formato inválido."
            )

        if not vector:
            raise EmbeddingError(
                "O Ollama retornou um vetor vazio."
            )

        validated: list[float] = []

        for value in vector:
            if isinstance(value, bool):
                raise EmbeddingError(
                    "O vetor contém um valor booleano inválido."
                )

            try:
                numeric_value = float(value)

            except (
                TypeError,
                ValueError,
            ) as error:
                raise EmbeddingError(
                    "O vetor contém um valor que não é numérico."
                ) from error

            if not math.isfinite(numeric_value):
                raise EmbeddingError(
                    "O vetor contém NaN ou infinito."
                )

            validated.append(numeric_value)

        return validated

    @staticmethod
    def _extract_error_message(
        response: httpx.Response,
    ) -> str:
        try:
            payload = response.json()

        except ValueError:
            payload = None

        if isinstance(payload, dict):
            error_message = payload.get("error")

            if error_message:
                return str(error_message)

        response_text = response.text.strip()

        if response_text:
            return response_text[:1000]

        return (
            f"HTTP {response.status_code} "
            "sem mensagem adicional."
        )

    def _request_embeddings(
        self,
        texts: list[str],
    ) -> EmbeddingBatch:
        payload: dict[str, Any] = {
            "model": self.config.model,
            "input": texts,
            "truncate": self.config.truncate,
            "keep_alive": self.config.keep_alive,
        }

        if self.config.dimensions is not None:
            payload["dimensions"] = (
                self.config.dimensions
            )

        try:
            response = self._client.post(
                "/api/embed",
                json=payload,
            )

        except httpx.ConnectError as error:
            raise EmbeddingError(
                "Não foi possível conectar ao Ollama. "
                "Confirme se o serviço está iniciado."
            ) from error

        except httpx.TimeoutException as error:
            raise EmbeddingError(
                "O Ollama excedeu o tempo limite ao "
                "gerar os embeddings."
            ) from error

        except httpx.HTTPError as error:
            raise EmbeddingError(
                f"Falha de comunicação com o Ollama: {error}"
            ) from error

        if not response.is_success:
            message = self._extract_error_message(
                response
            )

            raise EmbeddingError(
                "O Ollama não conseguiu gerar embeddings. "
                f"Motivo: {message}"
            )

        try:
            response_data = response.json()

        except ValueError as error:
            raise EmbeddingError(
                "O Ollama retornou uma resposta JSON inválida."
            ) from error

        if not isinstance(response_data, dict):
            raise EmbeddingError(
                "A resposta do Ollama não é um objeto JSON."
            )

        raw_vectors = response_data.get(
            "embeddings"
        )

        if not isinstance(raw_vectors, list):
            raise EmbeddingError(
                "A resposta do Ollama não contém 'embeddings'."
            )

        if len(raw_vectors) != len(texts):
            raise EmbeddingError(
                "A quantidade de vetores retornada não corresponde "
                "à quantidade de textos enviada."
            )

        vectors: list[list[float]] = []

        for raw_vector in raw_vectors:
            vector = self._validate_vector(
                raw_vector
            )

            if self.config.normalize:
                vector = self._normalize_vector(
                    vector
                )

            vectors.append(vector)

        dimensions = len(vectors[0])

        if any(
            len(vector) != dimensions
            for vector in vectors
        ):
            raise EmbeddingError(
                "O Ollama retornou vetores com dimensões diferentes."
            )

        if (
            self._known_dimensions is not None
            and dimensions != self._known_dimensions
        ):
            raise EmbeddingError(
                "A dimensão dos embeddings mudou durante a execução. "
                f"Esperado: {self._known_dimensions}. "
                f"Recebido: {dimensions}."
            )

        self._known_dimensions = dimensions

        returned_model = str(
            response_data.get(
                "model",
                self.config.model,
            )
        )

        return EmbeddingBatch(
            model=returned_model,
            vectors=vectors,
            dimensions=dimensions,
            input_count=len(texts),
        )

    @staticmethod
    def _split_batches(
        texts: list[str],
        batch_size: int,
    ) -> list[list[str]]:
        return [
            texts[index:index + batch_size]
            for index in range(
                0,
                len(texts),
                batch_size,
            )
        ]

    def embed_texts(
        self,
        texts: Sequence[str],
        *,
        prefix: str = "",
    ) -> list[list[float]]:
        """
        Gera embeddings para uma sequência de textos.
        """

        if isinstance(texts, str):
            raise EmbeddingError(
                "embed_texts espera uma sequência de strings, "
                "não uma string isolada."
            )

        prepared_texts = [
            self._prepare_text(
                text,
                prefix=prefix,
            )
            for text in texts
        ]

        if not prepared_texts:
            return []

        all_vectors: list[list[float]] = []

        for batch in self._split_batches(
            prepared_texts,
            self.config.batch_size,
        ):
            result = self._request_embeddings(
                batch
            )

            all_vectors.extend(
                result.vectors
            )

        return all_vectors

    def embed_documents(
        self,
        texts: Sequence[str],
    ) -> list[list[float]]:
        """
        Gera embeddings para trechos que serão indexados.
        """

        return self.embed_texts(
            texts,
            prefix=self.config.document_prefix,
        )

    def embed_query(
        self,
        text: str,
    ) -> list[float]:
        """
        Gera o embedding de uma consulta de pesquisa.
        """

        vectors = self.embed_texts(
            [text],
            prefix=self.config.query_prefix,
        )

        if not vectors:
            raise EmbeddingError(
                "Nenhum vetor foi gerado para a consulta."
            )

        return vectors[0]

    def check_connection(self) -> str:
        """
        Confirma se a API do Ollama está acessível.

        Este método não baixa nem carrega o modelo.
        """

        try:
            response = self._client.get(
                "/api/version"
            )

        except httpx.ConnectError as error:
            raise EmbeddingError(
                "O serviço do Ollama não está acessível."
            ) from error

        except httpx.TimeoutException as error:
            raise EmbeddingError(
                "O Ollama não respondeu dentro do tempo limite."
            ) from error

        except httpx.HTTPError as error:
            raise EmbeddingError(
                f"Erro ao consultar o Ollama: {error}"
            ) from error

        if not response.is_success:
            message = self._extract_error_message(
                response
            )

            raise EmbeddingError(
                f"Ollama respondeu com erro: {message}"
            )

        try:
            data = response.json()

        except ValueError as error:
            raise EmbeddingError(
                "O Ollama retornou uma versão inválida."
            ) from error

        version = str(
            data.get(
                "version",
                "desconhecida",
            )
        )

        return version