"""Speculative decoding control: propose draft tokens, then verify them.

Proposal here is prompt lookup (n-gram): if the last n tokens already occurred
earlier in the sequence, guess that what followed them then will follow now.
It needs no second model.

Verification is sample-and-compare. The backend samples the target model at
every drafted position in one forward pass. A draft is accepted while it
equals the target's own sample; the first mismatch is replaced by the target's
sample and ends the run. Because sampling randomness depends only on the
position, the output is identical to decoding without speculation.
"""
from __future__ import annotations

from typing import Sequence


class NgramProposer:
    def __init__(self, num_speculative_tokens: int, lookup_min: int, lookup_max: int) -> None:
        self.k = num_speculative_tokens
        self.lookup_min = lookup_min
        self.lookup_max = lookup_max

    def propose(self, token_ids: Sequence[int], limit: int | None = None) -> list[int]:
        """Up to k draft tokens, or none if no earlier occurrence of the suffix exists."""
        k = self.k if limit is None else min(self.k, limit)
        total = len(token_ids)
        if k <= 0 or total <= self.lookup_min:
            return []
        for n in range(min(self.lookup_max, total - 1), self.lookup_min - 1, -1):
            suffix = list(token_ids[total - n:])
            first = suffix[0]
            for start in range(total - n - 1, -1, -1):        # rightmost earlier match
                if token_ids[start] == first and list(token_ids[start:start + n]) == suffix:
                    draft = list(token_ids[start + n:start + n + k])
                    draft += [token_ids[-1]] * (k - len(draft))   # pad; verified like any draft
                    return draft
        return []


def verify(drafts: Sequence[int], sampled: Sequence[int]) -> int:
    """How many sampled tokens to keep: the accepted drafts plus one more.

    sampled[i] is the target's token after the verified tokens plus drafts[:i].
    """
    keep = 0
    for i, token in enumerate(sampled):
        keep = i + 1
        if i >= len(drafts) or drafts[i] != token:
            break
    return keep
