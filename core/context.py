from llm.ollama_client import ChatMessage


class ConversationContext:
    def __init__(
        self,
        system_prompt: str,
        stored_messages: list[ChatMessage] | None = None,
        max_history_messages: int = 30,
    ) -> None:
        self.system_prompt = system_prompt
        self.max_history_messages = max_history_messages
        self.messages: list[ChatMessage] = stored_messages or []

    def add(self, role: str, content: str) -> None:
        self.messages.append(
            {
                "role": role,
                "content": content,
            }
        )

    def build(self) -> list[ChatMessage]:
        recent_messages = self.messages[-self.max_history_messages:]

        return [
            {
                "role": "system",
                "content": self.system_prompt,
            },
            *recent_messages,
        ]

    def clear(self) -> None:
        self.messages.clear()
