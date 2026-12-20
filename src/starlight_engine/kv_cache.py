"""KV block pool, per-group managers and the coordinator that combines them.

Behaviour follows vLLM's documented design:

* Block 0 is the null block. It is never allocated and stands in for positions
  a group no longer keeps.
* Only full blocks are hashed. A hash chains the parent hash, the block's
  tokens and extra keys (image digests, and the cache salt on the first block).
* A freed block keeps its hash. Unhashed blocks go to the front of the free
  list and are reused first; hashed blocks go to the back and are evicted last.
* A request's blocks are freed tail first, so its deepest blocks are evicted
  before the prefix other requests may share.
* With several groups, a prefix hit is the longest length every group accepts.
"""
from __future__ import annotations

import hashlib
from array import array
from collections import OrderedDict

from .types import CacheGroup, EngineConfig, EngineRequest

NULL_BLOCK = 0
CacheKey = tuple[bytes, int]          # (block hash, group id)


class Block:
    __slots__ = ("block_id", "ref_cnt", "key")

    def __init__(self, block_id: int) -> None:
        self.block_id = block_id
        self.ref_cnt = 0
        self.key: CacheKey | None = None


class BlockPool:
    def __init__(self, num_blocks: int) -> None:
        self.blocks = [Block(i) for i in range(num_blocks)]
        self.capacity = num_blocks - 1
        self._free: OrderedDict[int, None] = OrderedDict((i, None) for i in range(1, num_blocks))
        self._cached: dict[CacheKey, dict[int, None]] = {}

    @property
    def num_free(self) -> int:
        return len(self._free)

    def lookup(self, key: CacheKey) -> Block | None:
        holders = self._cached.get(key)
        return self.blocks[next(iter(holders))] if holders else None

    def acquire(self, block: Block) -> None:
        """Take a reference on a cached block, pulling it off the free list."""
        if block.ref_cnt == 0:
            del self._free[block.block_id]
        block.ref_cnt += 1

    def allocate(self, n: int) -> list[int]:
        if n > len(self._free):
            raise RuntimeError("block pool exhausted")
        out = []
        for _ in range(n):
            block_id, _ = self._free.popitem(last=False)
            block = self.blocks[block_id]
            if block.key is not None:               # evict the cached prefix it held
                holders = self._cached[block.key]
                del holders[block_id]
                if not holders:
                    del self._cached[block.key]
                block.key = None
            block.ref_cnt = 1
            out.append(block_id)
        return out

    def release(self, block_ids) -> None:
        """Drop one reference per id, in the order given. Null blocks are ignored."""
        for block_id in block_ids:
            if block_id == NULL_BLOCK:
                continue
            block = self.blocks[block_id]
            block.ref_cnt -= 1
            if block.ref_cnt < 0:
                raise RuntimeError(f"block {block_id} released twice")
            if block.ref_cnt == 0:
                self._free[block_id] = None
                if block.key is None:
                    self._free.move_to_end(block_id, last=False)

    def set_key(self, block: Block, key: CacheKey) -> None:
        if block.key is None:
            block.key = key
            self._cached.setdefault(key, {})[block.block_id] = None


# ---- per-group managers -------------------------------------------------
class _FullAttention:
    cacheable = True

    def __init__(self, gid: int, spec: CacheGroup, block_size: int, pool: BlockPool) -> None:
        self.gid, self.spec, self.bs, self.pool = gid, spec, block_size, pool

    def blocks_needed(self, table_len: int, num_tokens: int) -> int:
        return max(0, -(-num_tokens // self.bs) - table_len)

    def reserve_needed(self, table_len: int, num_tokens: int) -> int:
        return self.blocks_needed(table_len, num_tokens)

    def find_hit(self, hashes: list[bytes], max_blocks: int) -> list[Block | None]:
        hit: list[Block | None] = []
        for block_hash in hashes[:max_blocks]:
            block = self.pool.lookup((block_hash, self.gid))
            if block is None:
                break
            hit.append(block)
        return hit

    def skip(self, table: list[int], num_computed: int) -> list[int]:
        return []


class _SlidingWindow(_FullAttention):
    """Keeps only the blocks that hold the last `sliding_window - 1` computed tokens."""

    def _first_useful(self, num_tokens: int) -> int:
        return max(0, num_tokens - (self.spec.sliding_window - 1)) // self.bs

    def reserve_needed(self, table_len: int, num_tokens: int) -> int:
        cap = -(-(self.spec.sliding_window - 1) // self.bs) + 1
        return min(self.blocks_needed(table_len, num_tokens), cap)

    def find_hit(self, hashes: list[bytes], max_blocks: int) -> list[Block | None]:
        # Scan right to left for the longest prefix whose window is fully cached.
        for length in range(min(max_blocks, len(hashes)), 0, -1):
            first = self._first_useful(length * self.bs)
            blocks = [self.pool.lookup((hashes[i], self.gid)) for i in range(first, length)]
            if all(b is not None for b in blocks):
                return [None] * first + blocks
        return []

    def skip(self, table: list[int], num_computed: int) -> list[int]:
        freed = []
        for i in range(min(self._first_useful(num_computed), len(table))):
            if table[i] != NULL_BLOCK:
                freed.append(table[i])
                table[i] = NULL_BLOCK
        return freed


class _State(_FullAttention):
    """One block of recurrent state per request. It cannot be shared between requests."""

    cacheable = False

    def blocks_needed(self, table_len: int, num_tokens: int) -> int:
        return 1 - table_len if table_len < 1 else 0

    def find_hit(self, hashes: list[bytes], max_blocks: int) -> list[Block | None]:
        return []


_MANAGERS = {"full": _FullAttention, "sliding_window": _SlidingWindow, "state": _State}


# ---- coordinator --------------------------------------------------------
class KVCacheManager:
    def __init__(self, config: EngineConfig) -> None:
        self.block_size = config.block_size
        self.watermark_blocks = int(config.watermark * config.usable_blocks)
        self.pool = BlockPool(config.num_blocks)
        self.groups = [_MANAGERS[spec.kind](gid, spec, config.block_size, self.pool)
                       for gid, spec in enumerate(config.cache_groups)]
        self.enabled = config.enable_prefix_caching and all(g.cacheable for g in self.groups)

    # ---- hashing ------------------------------------------------------
    def _extend_hashes(self, req: EngineRequest, num_blocks: int) -> None:
        bs = self.block_size
        while len(req.block_hashes) < num_blocks:
            i = len(req.block_hashes)
            lo, hi = i * bs, (i + 1) * bs
            digest = hashlib.sha256(req.block_hashes[-1] if i else b"")
            digest.update(array("Q", req.tokens(lo, hi)).tobytes())
            for item in req.mm_items:                 # which image, and which part of it
                if item.offset < hi and item.offset + item.length > lo:
                    digest.update(item.digest + (lo - item.offset).to_bytes(8, "little", signed=True))
            if i == 0 and req.cache_salt:
                digest.update(b"salt:" + req.cache_salt.encode("utf-8"))
            req.block_hashes.append(digest.digest()[:16])

    # ---- prefix lookup ------------------------------------------------
    def find_longest_cache_hit(self, req: EngineRequest) -> tuple[list[list[Block | None]], int]:
        """Per-group cached blocks and the hit length in tokens.

        The hit never covers the last token: it must be recomputed to get logits.
        """
        empty: list[list[Block | None]] = [[] for _ in self.groups]
        if not self.enabled:
            return empty, 0
        length = (req.num_tokens - 1) // self.block_size
        self._extend_hashes(req, length)
        hits = list(empty)
        stable = False
        while not stable and length > 0:               # iterate until every group agrees
            stable = True
            for group in self.groups:
                blocks = group.find_hit(req.block_hashes, length)
                if len(blocks) < length:
                    length, stable = len(blocks), False
                    break
                hits[group.gid] = blocks
        if length == 0:
            return empty, 0
        return hits, length * self.block_size

    # ---- allocation ---------------------------------------------------
    def allocate_slots(self, req: EngineRequest, num_tokens: int,
                       computed: list[list[Block | None]] | None = None, *,
                       reserve_tokens: int | None = None, apply_watermark: bool = False) -> bool:
        """Make every group's table cover positions [0, num_tokens). All groups or none.

        reserve_tokens asks that a longer sequence could also fit, without allocating it.
        """
        if not req.block_ids:
            req.block_ids = [[] for _ in self.groups]
        computed = computed or [[] for _ in self.groups]
        needs, check = [], 0
        for group in self.groups:
            have = len(req.block_ids[group.gid]) + len(computed[group.gid])
            need = group.blocks_needed(have, num_tokens)
            needs.append(need)
            check += max(need, group.reserve_needed(have, reserve_tokens or 0))
        reclaimed = {b.block_id for blocks in computed for b in blocks
                     if b is not None and b.ref_cnt == 0}
        available = self.pool.num_free - len(reclaimed)
        if apply_watermark:
            available -= self.watermark_blocks
        if check > available:
            return False
        for group in self.groups:
            table = req.block_ids[group.gid]
            for block in computed[group.gid]:
                if block is None:
                    table.append(NULL_BLOCK)
                else:
                    self.pool.acquire(block)
                    table.append(block.block_id)
            table.extend(self.pool.allocate(needs[group.gid]))
        return True

    # ---- after a step -------------------------------------------------
    def cache_blocks(self, req: EngineRequest) -> None:
        """Offer newly completed, verified full blocks to the prefix cache."""
        if not self.enabled:
            return
        full = min(req.num_computed_tokens, req.num_tokens) // self.block_size
        if full <= req.num_committed_blocks:
            return
        self._extend_hashes(req, full)
        for i in range(req.num_committed_blocks, full):
            for group in self.groups:
                block_id = req.block_ids[group.gid][i]
                if block_id != NULL_BLOCK:
                    self.pool.set_key(self.pool.blocks[block_id], (req.block_hashes[i], group.gid))
        req.num_committed_blocks = full

    def remove_skipped_blocks(self, req: EngineRequest) -> None:
        """Free blocks a group no longer needs, such as those behind a sliding window."""
        for group in self.groups:
            freed = group.skip(req.block_ids[group.gid], req.num_computed_tokens)
            if freed:
                self.pool.release(reversed(freed))

    def free(self, req: EngineRequest) -> None:
        tables = req.block_ids
        ordered = [table[i] for i in range(max((len(t) for t in tables), default=0) - 1, -1, -1)
                   for table in tables if i < len(table)]
        self.pool.release(ordered)
        req.block_ids = []
        req.num_committed_blocks = 0
