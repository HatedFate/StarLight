"""Encoder cache: which image-encoder outputs are resident, and for whom.

Entries are keyed by content digest, so two requests showing the same image
share one entry. An entry with no users stays until space is needed; the
oldest unused entry is evicted first.
"""
from __future__ import annotations

from collections import OrderedDict


class EncoderCacheManager:
    def __init__(self, capacity: int) -> None:
        self.capacity = capacity
        self.used = 0
        self._size: dict[bytes, int] = {}
        self._users: dict[bytes, set[str]] = {}
        self._unused: OrderedDict[bytes, None] = OrderedDict()

    def has(self, digest: bytes) -> bool:
        return digest in self._size

    def can_allocate(self, size: int, pending: int = 0) -> bool:
        """True if size more tokens fit, evicting unused entries if that is what it takes."""
        while self.used + pending + size > self.capacity and self._unused:
            digest, _ = self._unused.popitem(last=False)
            self.used -= self._size.pop(digest)
            del self._users[digest]
        return self.used + pending + size <= self.capacity

    def allocate(self, digest: bytes, size: int, request_id: str) -> None:
        self._size[digest] = size
        self._users[digest] = {request_id}
        self.used += size

    def acquire(self, digest: bytes, request_id: str) -> None:
        self._users[digest].add(request_id)
        self._unused.pop(digest, None)

    def release(self, digest: bytes, request_id: str) -> None:
        users = self._users.get(digest)
        if users is None:
            return
        users.discard(request_id)
        if not users:
            self._unused[digest] = None

    def any_user(self, digest: bytes) -> str | None:
        users = self._users.get(digest)
        return next(iter(users)) if users else None

    def discard(self, digest: bytes) -> None:
        """Drop an entry whose output was never computed."""
        if digest in self._size:
            self.used -= self._size.pop(digest)
            del self._users[digest]
            self._unused.pop(digest, None)
