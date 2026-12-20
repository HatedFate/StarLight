"""Frame memory: one overwriteable latest slot, a bounded ring and optional retrieval."""
from __future__ import annotations

import math
import re
import zlib
from dataclasses import dataclass
from typing import Protocol

from ..core.config import Config
from .imaging import diff, distinct
from ..core.records import Frame


class Embedder(Protocol):
    def embed_text(self, text: str) -> tuple[float, ...]: ...
    def embed_frame(self, frame: Frame) -> tuple[float, ...]: ...


class HashingEmbedder:
    """Offline stand-in for a joint text-image embedding model.

    Text and frames land in the same space by hashing words: the query's words
    on one side, the frame's element labels and roles on the other.
    """

    def __init__(self, dim: int = 64) -> None:
        self.dim = dim

    def _embed(self, words: list[str]) -> tuple[float, ...]:
        vec = [0.0] * self.dim
        for word in words:
            vec[zlib.crc32(word.encode("utf-8")) % self.dim] += 1.0
        norm = math.sqrt(sum(v * v for v in vec))
        return tuple(v / norm for v in vec) if norm else tuple(vec)

    def embed_text(self, text: str) -> tuple[float, ...]:
        return self._embed(re.findall(r"\w+", text.lower()))

    def embed_frame(self, frame: Frame) -> tuple[float, ...]:
        words: list[str] = []
        for element in frame.ui_map:
            words += re.findall(r"\w+", f"{element.role} {element.label}".lower())
        return self._embed(words)


@dataclass
class _Entry:
    frame: Frame
    change: float          # thumbnail difference from the previous retained frame, in [0, 1]
    transition: bool       # focus, modal or window differed from the previous retained frame
    embedding: tuple[float, ...] | None = None


class FrameMemory:
    def __init__(self, config: Config, embedder: Embedder | None = None, metrics=None) -> None:
        self.cfg = config
        self.embedder = embedder
        self.metrics = metrics
        self.latest: Frame | None = None
        self._ring: list[_Entry] = []
        self._bytes = 0

    # ---- storage ------------------------------------------------------
    def put(self, frame: Frame) -> None:
        """Publish frame as latest. The displaced frame is kept only if it is distinct."""
        previous, self.latest = self.latest, frame
        if previous is None:
            return
        last = self._ring[-1].frame if self._ring else None
        if last is None:
            change, transition = 1.0, True
        else:
            change = diff(previous.thumbnail, last.thumbnail)
            transition = ((previous.focus_id, previous.modal_id, previous.window_id)
                          != (last.focus_id, last.modal_id, last.window_id))
        if not transition and not distinct(previous.thumbnail, last.thumbnail, self.cfg):
            return
        self._ring.append(_Entry(previous, change, transition))
        self._bytes += previous.nbytes
        self._evict()
        if self.metrics is not None:
            self.metrics.peak_ring_bytes = max(self.metrics.peak_ring_bytes, self._bytes)

    def _evict(self) -> None:
        while self._ring and (len(self._ring) > self.cfg.ring_max_frames
                              or self._bytes > self.cfg.ring_max_bytes):
            # Focus and modal transitions outlive ordinary frames while space permits.
            index = next((i for i, e in enumerate(self._ring) if not e.transition), 0)
            self._bytes -= self._ring.pop(index).frame.nbytes

    def clear(self) -> None:
        self.latest = None
        self._ring.clear()
        self._bytes = 0

    @property
    def count(self) -> int:
        return len(self._ring)

    @property
    def nbytes(self) -> int:
        return self._bytes

    def history(self) -> list[Frame]:
        return [entry.frame for entry in self._ring]

    # ---- embeddings ---------------------------------------------------
    def pending_embeddings(self) -> list[Frame]:
        return [entry.frame for entry in self._ring if entry.embedding is None]

    def set_embedding(self, frame_id: int, embedding: tuple[float, ...]) -> None:
        for entry in self._ring:
            if entry.frame.id == frame_id:
                entry.embedding = embedding
                return                          # results for evicted frames are ignored

    # ---- retrieval ----------------------------------------------------
    def search(self, query: str, k: int, now_ns: int) -> list[Frame]:
        """Up to k relevant past frames, oldest first. Without embeddings the result is
        empty, unless retrieval_without_embeddings ranks by recency and change alone."""
        cfg = self.cfg
        fallback = cfg.retrieval_without_embeddings
        if (self.embedder is None and not fallback) or k < 1 or self.latest is None:
            return []
        query_vec = self.embedder.embed_text(query) if self.embedder is not None else ()
        scored = []
        for entry in self._ring:
            frame = entry.frame
            if frame.id == self.latest.id or (entry.embedding is None and not fallback):
                continue
            same_state = ((frame.focus_id, frame.modal_id, frame.window_id)
                          == (self.latest.focus_id, self.latest.modal_id, self.latest.window_id))
            if same_state and not distinct(frame.thumbnail, self.latest.thumbnail, cfg):
                continue                        # near duplicate of the current screen
            cosine = sum(a * b for a, b in zip(query_vec, entry.embedding or ()))
            similarity = (1 + cosine) / 2             # 0.5 (neutral) when there is no embedding
            age_s = max(0, now_ns - frame.capture_start_ns) / 1e9
            recency = math.exp(-age_s / cfg.recency_tau_s)
            score = (cfg.weight_similarity * similarity + cfg.weight_recency * recency
                     + cfg.weight_change * min(1.0, entry.change))
            scored.append((score, frame.id, frame))
        scored.sort(key=lambda item: (-item[0], -item[1]))   # ties go to the newer frame
        return sorted((item[2] for item in scored[:k]), key=lambda f: f.id)
