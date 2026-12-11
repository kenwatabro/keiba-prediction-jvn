"""Running-style and pace estimate from netkeiba's past-five-runs page.

This is a transparent rule of thumb, not a model:
- Each runner's expected early position is the mean first-corner position
  (as a share of the field, 0 = front) over its recent runs on the page.
  Without passing data it falls back to netkeiba's running-style label.
- The pace call counts likely front-runners: three or more 逃げ, or two 逃げ with
  many 先行, is ハイ; no clear 逃げ and few 先行 is スロー; anything else ミドル.
"""

from __future__ import annotations

from dataclasses import dataclass
from statistics import mean

STYLES = ("逃げ", "先行", "差し", "追込")
LABEL_TO_STYLE = {"逃": "逃げ", "大": "逃げ", "先": "先行", "差": "差し", "追": "追込"}
STYLE_DEFAULT_POSITION = {"逃げ": 0.02, "先行": 0.25, "差し": 0.6, "追込": 0.9}
FAVOURED = {"ハイ": ("差し", "追込"), "ミドル": ("先行", "差し"), "スロー": ("逃げ", "先行")}
RECENT_RUNS = 5


@dataclass
class RunnerStyle:
    umaban: int
    style: str | None
    position: float | None  # 0 = front, 1 = rear
    runs_used: int


@dataclass
class PaceCall:
    pace: str | None  # ハイ / ミドル / スロー, None when too little data
    nige: int
    senko: int
    known: int
    favoured: tuple[str, ...]


def style_from_position(position: float) -> str:
    if position <= 0.1:
        return "逃げ"
    if position <= 0.35:
        return "先行"
    if position <= 0.7:
        return "差し"
    return "追込"


def runner_style(umaban: int, label: str, first_corner_pcts: list[float | None]) -> RunnerStyle:
    pcts = [p for p in first_corner_pcts[:RECENT_RUNS] if p is not None]
    labelled = LABEL_TO_STYLE.get(label)
    if pcts:
        position = mean(pcts)
        return RunnerStyle(umaban, labelled or style_from_position(position), position, len(pcts))
    if labelled:
        return RunnerStyle(umaban, labelled, STYLE_DEFAULT_POSITION[labelled], 0)
    return RunnerStyle(umaban, None, None, 0)


def call_pace(styles: list[RunnerStyle]) -> PaceCall:
    known = [s for s in styles if s.style]
    nige = sum(1 for s in known if s.style == "逃げ")
    senko = sum(1 for s in known if s.style == "先行")
    if len(known) < max(3, len(styles) // 2):
        return PaceCall(None, nige, senko, len(known), ())
    front_share = (nige + senko) / len(known)
    if nige >= 3 or (nige >= 2 and front_share >= 0.4):
        pace = "ハイ"
    elif nige == 0 or (nige == 1 and front_share <= 0.25):
        pace = "スロー"
    else:
        pace = "ミドル"
    return PaceCall(pace, nige, senko, len(known), FAVOURED[pace])


def formation(styles: list[RunnerStyle], lanes: int = 4) -> list[dict[str, float | int | str]]:
    """Place runners for the formation diagram: x from rear (0) to front (1), lanes avoid overlap."""
    placed = sorted((s for s in styles if s.position is not None), key=lambda s: (s.position, s.umaban))
    out = []
    last_x_by_lane: dict[int, float] = {}
    for s in placed:
        x = 1.0 - float(s.position)
        lane = next((i for i in range(lanes) if last_x_by_lane.get(i, 9.0) - x >= 0.07), None)
        if lane is None:
            lane = min(range(lanes), key=lambda i: last_x_by_lane.get(i, 9.0))
        last_x_by_lane[lane] = x
        out.append({"umaban": s.umaban, "x": round(x, 3), "lane": lane, "style": s.style or ""})
    return out
