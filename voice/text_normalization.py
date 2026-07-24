from __future__ import annotations

import html
import re
import unicodedata


_MARKDOWN_LINK = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_URL = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_CODE_FENCE = re.compile(r"```(?:\w+)?|```")
_LIST_PREFIX = re.compile(r"(?m)^\s*(?:[-+•]|\d+[.)])\s+")
_SPACE = re.compile(r"[ \t]+")
_LINE_SPACE = re.compile(r"\s*\n\s*")


def sanitize_for_speech(text: str) -> str:
    value = html.unescape(str(text or ""))
    value = _MARKDOWN_LINK.sub(r"\1", value)
    value = _URL.sub("", value)
    value = _CODE_FENCE.sub("", value)
    value = _LIST_PREFIX.sub("", value)
    value = value.translate(
        str.maketrans(
            {
                "*": "",
                "_": " ",
                "`": "",
                "#": "",
                "~": "",
                "|": " ",
                ">": "",
            }
        )
    )
    cleaned: list[str] = []
    for character in value:
        codepoint = ord(character)
        category = unicodedata.category(character)
        if category in {"Cs", "So"}:
            continue
        if (
            0x1F1E6 <= codepoint <= 0x1F1FF
            or 0x1F3FB <= codepoint <= 0x1F3FF
            or codepoint in {0x200D, 0xFE0E, 0xFE0F}
        ):
            continue
        cleaned.append(character)
    value = "".join(cleaned)
    value = _LINE_SPACE.sub(". ", value)
    value = _SPACE.sub(" ", value)
    value = re.sub(r"\s+([,.;:!?])", r"\1", value)
    value = re.sub(r"([.!?])(?:\s*\1)+", r"\1", value)
    return value.strip(" \t\r\n.-")
