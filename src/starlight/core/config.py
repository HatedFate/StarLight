"""All tunable parameters in one place. Values are the specification's defaults."""
from __future__ import annotations

import json
from dataclasses import dataclass, fields


@dataclass(frozen=True)
class Config:
    # capture and frame memory
    capture_hz: float = 10.0
    ring_max_frames: int = 32
    ring_max_bytes: int = 64 * 1024 * 1024
    thumbnail_wh: tuple[int, int] = (32, 18)
    distinct_threshold: float = 0.002      # mean thumbnail difference that makes a frame distinct
    distinct_cell_threshold: float = 0.06  # or: one thumbnail cell differs by this much (small changes)
    capture_idle_hz: float = 2.0           # capture rate while no task is running
    model_max_edge: int = 1280             # long edge of the image a real adapter sends the model
    settle_max_ms: float = 0.0             # wait up to this long for the screen to stop changing
                                           # before a decision; 0 decides on the first fresh frame
    image_format: str = "auto"             # png, jpeg (needs Pillow), or auto: jpeg if available
    jpeg_quality: int = 70

    # visual retrieval
    retrieval_k: int = 2
    weight_similarity: float = 0.70
    weight_recency: float = 0.20
    weight_change: float = 0.10
    recency_tau_s: float = 30.0
    single_image_model: bool = False       # true disables retrieval
    retrieval_without_embeddings: bool = False   # rank by recency and change when there is
                                                 # no embedding (adapters without accessibility)

    # controller timing and limits
    request_deadline_s: float = 10.0
    effect_deadline_s: float = 2.0
    max_inference_retries: int = 1
    max_consecutive_waits: int = 3
    max_consecutive_rejections: int = 3

    # local gate
    dry_run: bool = True                   # accept proposals but send no input
    gate_max_frame_age_ms: float = 500.0   # newest frame must be this fresh at dispatch
    region_px: int = 32                    # target box side when no element is under the click
    region_threshold: float = 0.05         # pixel difference that counts as a changed region
    open_allowlist: tuple[str, ...] = ()   # targets `open` may launch; compared case-insensitively
    blocked_chords: tuple[str, ...] = (    # `press` chords that are never sent
        "cmd+q", "cmd+shift+q", "alt+f4", "ctrl+alt+delete", "ctrl+cmd+q",
        "cmd+alt+esc", "ctrl+shift+esc", "cmd+shift+delete", "cmd+alt+shift+esc")
    confirm_keys: tuple[str, ...] = ()     # `press` chords that need user approval (e.g. "enter")
    max_held_keys: int = 4
    smooth_input: bool = True              # the pointer travels to its target and text is typed
                                           # key by key, at a pace a person can follow (adds up
                                           # to about 0.4 s to a click and 0.9 s to typing)
    targets: bool = False                  # the desktop lists the controls and text it finds
                                           # on screen: they are hints for aiming, shown to
                                           # the model and acted on by number as a plain
                                           # click. Set for desktops that can (bootstrap).
    max_targets: int = 40                  # how many are listed with a frame
    ocr: bool = True                       # add recognised text to the list where the OS can
    snap_px: int = 10                      # a click this close to a small listed target goes
                                           # to its centre; 0 turns that off
    zoom_look: bool = False                # before a click aimed by coordinates, show the model
                                           # a magnified view around the point and let it place
                                           # the click again. One short extra request per such
                                           # click. Stateful (conversation) sessions only.
    zoom_fraction: float = 1 / 3           # share of the image's width and height magnified
    zoom_scale: int = 2                    # how much it is enlarged
    after_frames: int = 3                  # views of the screen the model gets after an
                                           # action, the last one being CURRENT; 1 = one
    after_frame_gap_ms: float = 350.0      # time between those views
    after_glance_scale: float = 0.5        # size of the earlier views; only CURRENT is full size
    pause_on_unknown: bool = False         # pause when an action's effect was not seen;
                                           # off: tell the model and carry on
    detect_takeover: bool = True           # pause when the user touches the mouse or keyboard
    takeover_grace_s: float = 0.35         # ignore input this soon after our own

    # model request
    model: str = "model"                   # the name the model server serves; set per run
    max_tokens: int = 256                  # room for a spoken reply, not just a command
    context_window: int = 8192
    image_patch_px: int = 28               # image token estimate: one token per patch
    message_overhead_tokens: int = 32

    # command parser
    # conversation mode: one growing prompt per session, so the server can keep its state
    conversation: bool = False
    conversation_keep_frames: int = 3      # frames carried into a fresh conversation
    conversation_rebase_fraction: float = 0.70   # start afresh past this share of the context

    # What the model is asked to write. "json": one object per reply, which says whether
    # it is acting or talking: {"command": "click 320 180"} or {"response": "Hello"}.
    # A bare command line is still accepted. "line": the bare command line only.
    reply_format: str = "json"
    max_commands_per_reply: int = 3        # commands the model may list in one reply; each
                                           # runs only after the one before it took effect
    constrain_output: bool = False         # send the reply's JSON schema with each request, for
                                           # servers (vLLM, SGLang) that can enforce it
    parser_max_bytes: int = 1024
    parser_lenient: bool = False           # skip blank/code-fence lines before the command
    coordinate_space: str = "pixel"        # what the model answers in: pixel or norm1000
    reasoning_effort: str | None = None    # sent to hosted APIs that accept it
    enabled_commands: tuple[str, ...] = ("click", "wait", "done")

    log_path: str | None = None            # JSONL of ids, timestamps and outcomes

    def __post_init__(self) -> None:
        for name in ("thumbnail_wh", "enabled_commands", "open_allowlist", "blocked_chords",
                     "confirm_keys"):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        if self.capture_hz <= 0 or self.ring_max_frames < 1 or self.ring_max_bytes < 1:
            raise ValueError("capture_hz, ring_max_frames and ring_max_bytes must be positive")
        if self.reply_format not in ("json", "line"):
            raise ValueError("reply_format must be json or line")
        if self.coordinate_space not in ("pixel", "norm1000"):
            raise ValueError("coordinate_space must be pixel or norm1000")
        if self.image_format not in ("auto", "png", "jpeg"):
            raise ValueError("image_format must be auto, png or jpeg")
        from .commands import ALL_COMMANDS
        unknown = sorted(set(self.enabled_commands) - set(ALL_COMMANDS))
        if unknown:
            raise ValueError(f"unknown commands: {', '.join(unknown)}")
        if self.max_tokens < 1 or self.context_window <= self.max_tokens:
            raise ValueError("context_window must exceed max_tokens")

    @property
    def request_deadline_ns(self) -> int:
        return int(self.request_deadline_s * 1e9)

    @property
    def effect_deadline_ns(self) -> int:
        return int(self.effect_deadline_s * 1e9)

    @property
    def gate_max_frame_age_ns(self) -> int:
        return int(self.gate_max_frame_age_ms * 1e6)

    @classmethod
    def from_json(cls, path: str) -> "Config":
        with open(path, encoding="utf-8") as handle:
            data = json.load(handle)
        known = {f.name for f in fields(cls)}
        unknown = sorted(set(data) - known)
        if unknown:
            raise ValueError(f"unknown config keys: {', '.join(unknown)}")
        return cls(**data)
