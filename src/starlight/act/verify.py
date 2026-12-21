"""What a command is expected to do, and whether a later frame shows it."""
from __future__ import annotations

from ..capture.imaging import distinct, region_diff
from ..core.config import Config
from ..core.records import (Action, BBox, Click, Command, Drag, ELEMENT_COMMANDS, ExpectedEffect,
                       Focus, Frame, Hold, Move, Release, Type, TypeElement, UIElement)


class UnknownElement(ValueError):
    """An element command names an id that is not in its source frame."""


def _box(x: int, y: int, size: int) -> BBox:
    half = size // 2
    return (max(0, x - half), max(0, y - half), size, size)


def _element(frame: Frame, element_id: int) -> UIElement:
    for element in frame.ui_map:
        if element.id == element_id:
            return element
    raise UnknownElement(element_id)


def snap(frame: Frame, x: int, y: int, within: int, small: int = 200) -> tuple[int, int]:
    """The centre of the small listed target at or within `within` pixels of a point, or
    the point itself. Large targets (a document, a list) are left alone: where in them
    the click lands matters."""
    best, best_gap = None, within + 1
    for element in frame.ui_map:
        ex, ey, ew, eh = element.bbox
        if max(ew, eh) > small:
            continue
        gap = max(ex - x, x - (ex + ew - 1), ey - y, y - (ey + eh - 1), 0)
        if gap < best_gap:
            best, best_gap = element, gap
    return center(best) if best is not None else (x, y)


def center(element: UIElement) -> tuple[int, int]:
    x, y, w, h = element.bbox
    return x + w // 2, y + h // 2


def expected_effect(command: Command, frame: Frame, region_px: int,
                    soft: bool = False) -> tuple[ExpectedEffect, BBox]:
    """The effect to look for and the pixel region the decision depends on. The region is
    empty (zero size) for commands that have no target on screen. With `soft`, the
    frame's element list is a set of hints and not a full account of the screen, so
    effects are judged by pixels alone."""
    if soft and not isinstance(command, ELEMENT_COMMANDS):
        if isinstance(command, Click):
            return ExpectedEffect("change", None), _box(command.x, command.y, region_px)
        if isinstance(command, Type):
            return ExpectedEffect("screen", None), (0, 0, 0, 0)
        if isinstance(command, Drag):
            return ExpectedEffect("screen", None), _box(command.x, command.y, region_px)
    if isinstance(command, ELEMENT_COMMANDS):
        element = _element(frame, command.element_id)
        if isinstance(command, TypeElement):
            return ExpectedEffect("value", element), element.bbox
        kind = "focus" if isinstance(command, Focus) or element.role == "input" else \
            {"button": "activate"}.get(element.role, "change")
        return ExpectedEffect(kind, element), element.bbox
    if isinstance(command, Click):
        element = frame.element_at(command.x, command.y)
        if element is None:
            return ExpectedEffect("change", None), _box(command.x, command.y, region_px)
        kind = {"input": "focus", "button": "activate"}.get(element.role, "change")
        if command.button != "left":
            kind = "screen"                         # a context menu, not the element's action
        return ExpectedEffect(kind, element), element.bbox
    if isinstance(command, Move):
        return ExpectedEffect("none", None), _box(command.x, command.y, region_px)
    if isinstance(command, Drag):
        return (ExpectedEffect("screen", frame.element_at(command.x, command.y)),
                _box(command.x, command.y, region_px))
    if hasattr(command, "x"):                       # scroll
        return ExpectedEffect("screen", None), _box(command.x, command.y, region_px)
    if isinstance(command, Type):
        focused = frame.focused()
        return ExpectedEffect("value" if focused is not None else "screen", focused), (0, 0, 0, 0)
    if isinstance(command, (Hold, Release)):
        return ExpectedEffect("none", None), (0, 0, 0, 0)
    return ExpectedEffect("screen", None), (0, 0, 0, 0)     # press, open


def check_effect(action: Action, pinned: Frame, frame: Frame, cfg: Config) -> bool:
    """True only on positive evidence. The caller has already checked frame is new enough."""
    effect = action.expected_effect
    target = effect.element
    if effect.kind == "none":
        return True
    if effect.kind == "focus" and target is not None:
        focused = frame.focused()
        return (focused is not None and focused.role == target.role
                and focused.label == target.label)
    if effect.kind == "activate" and target is not None:
        now = frame.find_like(target)
        return now is None or now.state != target.state or frame.modal_id != pinned.modal_id
    if effect.kind == "value" and target is not None:
        now = frame.find_like(target)
        return now is not None and now.state != target.state
    if effect.kind == "screen" or action.region[2] == 0:
        return ((frame.window_id, frame.modal_id, frame.focus_id)
                != (pinned.window_id, pinned.modal_id, pinned.focus_id)
                or distinct(pinned.thumbnail, frame.thumbnail, cfg))
    return region_diff(pinned.image, frame.image, action.region) > cfg.region_threshold
