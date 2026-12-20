"""Tokenizer interface and the byte-level tokenizer used offline.

A supplied model brings its own tokenizer and chat template by implementing
the Tokenizer protocol. The byte tokenizer is one token per UTF-8 byte, with
one placeholder token per image patch.
"""
from __future__ import annotations

import codecs
from dataclasses import dataclass
from typing import Protocol

from .types import MMItem

EOS_ID = 256
IMAGE_ID = 257
VOCAB_SIZE = 258
IMAGE_PATCH_PX = 28


def encode_text(text: str) -> list[int]:
    return list(text.encode("utf-8"))


def image_token_count(width: int, height: int, patch: int = IMAGE_PATCH_PX) -> int:
    return -(-width // patch) * -(-height // patch)


class IncrementalDetokenizer:
    """Turns byte tokens back into text without splitting multi-byte characters."""

    def __init__(self) -> None:
        self._decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")

    def feed(self, token_ids) -> str:
        data = bytes(t for t in token_ids if t < 256)
        return self._decoder.decode(data) if data else ""

    def flush(self) -> str:
        return self._decoder.decode(b"", final=True)


@dataclass(frozen=True)
class ImagePart:
    width: int
    height: int
    digest: bytes


@dataclass(frozen=True)
class ChatMessage:
    role: str
    parts: tuple  # of str | ImagePart


@dataclass(frozen=True)
class ChatContext:
    """Parsed chat request. This is what a scripted model policy receives."""

    messages: tuple[ChatMessage, ...]

    @property
    def text(self) -> str:
        return "\n".join(p for m in self.messages for p in m.parts if isinstance(p, str))

    @property
    def images(self) -> list[ImagePart]:
        return [p for m in self.messages for p in m.parts if isinstance(p, ImagePart)]


class Tokenizer(Protocol):
    vocab_size: int
    eos_token_ids: tuple[int, ...]

    def encode(self, text: str) -> list[int]: ...
    def decode(self, token_ids) -> str: ...
    def detokenizer(self): ...            # object with feed(token_ids) -> str and flush() -> str
    def apply_chat_template(self, ctx: ChatContext) -> tuple[list[int], tuple[MMItem, ...]]: ...


class ByteTokenizer:
    vocab_size = VOCAB_SIZE
    eos_token_ids = (EOS_ID,)

    def encode(self, text: str) -> list[int]:
        return encode_text(text)

    def decode(self, token_ids) -> str:
        return bytes(t for t in token_ids if t < 256).decode("utf-8", errors="replace")

    def detokenizer(self) -> IncrementalDetokenizer:
        return IncrementalDetokenizer()

    def apply_chat_template(self, ctx: ChatContext) -> tuple[list[int], tuple[MMItem, ...]]:
        ids: list[int] = []
        items: list[MMItem] = []
        for message in ctx.messages:
            ids += encode_text(f"<|{message.role}|>\n")
            for part in message.parts:
                if isinstance(part, ImagePart):
                    count = image_token_count(part.width, part.height)
                    items.append(MMItem(part.digest, len(ids), count))
                    ids += [IMAGE_ID] * count
                else:
                    ids += encode_text(part)
            ids += encode_text("<|end|>\n")
        ids += encode_text("<|assistant|>\n")
        return ids, tuple(items)
