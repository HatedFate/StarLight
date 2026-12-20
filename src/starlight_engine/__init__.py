"""StarLight engine: an inference-engine control plane shaped like vLLM V1 and SGLang.

It schedules requests, manages KV blocks with prefix reuse for several model
types, budgets the image encoder, drives speculative decoding and streams
OpenAI-style chat completions. The forward pass belongs to a backend: the
scripted backend for offline use, or one built on supplied weights and kernels.
"""
from .backend import KVCorruption, ModelBackend, ScriptedBackend, SequenceWork, StepBatch
from .engine import AsyncLLM, EngineCore, EngineDeadError
from .openai_api import APIError, OpenAIServing
from .sampler import SampledToken, sample
from .tokenizer import ByteTokenizer, ChatContext, ChatMessage, ImagePart, Tokenizer
from .types import (CacheGroup, EngineConfig, EngineRequest, MMItem, RequestOutput,
                    RequestStatus, SamplingParams)

__all__ = [
    "APIError", "AsyncLLM", "ByteTokenizer", "CacheGroup", "ChatContext", "ChatMessage",
    "EngineConfig", "EngineCore", "EngineDeadError", "EngineRequest", "ImagePart",
    "KVCorruption", "MMItem", "ModelBackend", "OpenAIServing", "RequestOutput",
    "RequestStatus", "SampledToken", "SamplingParams", "ScriptedBackend", "SequenceWork",
    "StepBatch", "Tokenizer", "sample",
]
