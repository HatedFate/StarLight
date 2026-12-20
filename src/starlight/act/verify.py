"""What a click is expected to do, and whether a later frame shows it."""
from __future__ import annotations

from ..capture.imaging import region_diff
from ..records import Action, BBox, Click, ExpectedEffect, Frame


def expected_effect(command: Click, frame: Frame, region_px: int) -> tuple[ExpectedEffect, BBox]:
    """The effect to look for and the pixel region the decision depends on."""
    element = frame.element_at(command.x, command.y)
    if element is None:
        half = region_px // 2
        region = (max(0, command.x - half), max(0, command.y - half), region_px, region_px)
        return ExpectedEffect("change", None), region
    kind = {"input": "focus", "button": "activate"}.get(element.role, "change")
    return ExpectedEffect(kind, element), element.bbox


def check_effect(action: Action, pinned: Frame, frame: Frame, threshold: float) -> bool:
    """True only on positive evidence. The caller has already checked frame is new enough."""
    effect = action.expected_effect
    target = effect.element
    if effect.kind == "focus" and target is not None:
        focused = frame.focused()
        return (focused is not None and focused.role == target.role
                and focused.label == target.label)
    if effect.kind == "activate" and target is not None:
        now = frame.find_like(target)
        return now is None or now.state != target.state or frame.modal_id != pinned.modal_id
    return region_diff(pinned.image, frame.image, action.region) > threshold
