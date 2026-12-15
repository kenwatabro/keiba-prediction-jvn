"""Game-style status ranks (S〜F) for runners.

Each parameter is a column the Friday package already carries; the rank is the
runner's percentile within the same race (S = top 5% in the race), so even
maiden or 1-win classes clearly show who stands out in the field.
Runners without the underlying history get no rank.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from typing import Callable

GRADE_CUTS = (("S", 0.95), ("A", 0.85), ("B", 0.70), ("C", 0.50), ("D", 0.30), ("E", 0.15))


def _f(row: dict, key: str) -> float | None:
    value = row.get(key)
    if value in (None, ""):
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if out == out else None  # drop NaN


def _starts(row: dict) -> float:
    return _f(row, "HorseStartsBefore") or 0.0


def _speed(row: dict) -> float | None:
    if _starts(row) <= 0:
        return None
    val = _f(row, "Last3MaxSpeedFig")
    return val if val is not None else _f(row, "BestSpeedFigBefore")


def _finish_kick(row: dict) -> float | None:
    rank = _f(row, "Last3MeanHaronL3Rank")
    return -rank if rank is not None and _starts(row) > 0 else None


def _consistency(row: dict) -> float | None:
    """Higher when recent finish percentile is near the front and finish std is small."""
    if _starts(row) <= 0:
        return None
    pct = _f(row, "HorseLast3AvgFinishPct")
    if pct is None:
        pct = _f(row, "HorseAvgFinishPctBefore")
    if pct is None:
        return None
    std = _f(row, "HorseLast3FinishStd") or 0.0
    penalty = 0.025 * std if _starts(row) >= 2 else 0.0
    return -(pct + penalty)


def _aptitude(row: dict) -> float | None:
    """Top-3 rate at today's venue, exact distance, and distance bucket, shrunk toward 25%."""
    pairs = [
        (_f(row, "HorseSameDistanceStartsBefore") or 0.0, _f(row, "HorseSameDistanceTop3RateBefore") or 0.0, 1.0),
        (_f(row, "HorseSameVenueStartsBefore") or 0.0, _f(row, "HorseSameVenueTop3RateBefore") or 0.0, 1.0),
        (_f(row, "HorseDistanceBucketStartsBefore") or 0.0, _f(row, "HorseDistanceBucketTop3RateBefore") or 0.0, 0.5),
    ]
    weighted_starts = sum(n * w for n, _, w in pairs)
    if weighted_starts <= 0:
        return None
    weighted_hits = sum(n * r * w for n, r, w in pairs)
    return (weighted_hits + 0.25 * 2.0) / (weighted_starts + 2.0)


def _team(row: dict) -> float | None:
    """Combined jockey (70%) and trainer (30%) smoothed win rate."""
    j = _f(row, "JockeyWinRateSmoothBefore")
    t = _f(row, "TrainerWinRateSmoothBefore")
    if j is None and t is None:
        return None
    if j is None:
        return t
    if t is None:
        return j
    return 0.7 * j + 0.3 * t


def _form(row: dict) -> float | None:
    return _f(row, "SpeedFigTrend") if _starts(row) >= 2 else None


def jockey_win_rate(row: dict) -> float | None:
    return _f(row, "JockeyWinRateSmoothBefore")


PARAMS: tuple[tuple[str, str, Callable[[dict], float | None], str], ...] = (
    ("speed", "スピード", _speed, "近3走の最高スピード指数"),
    ("kick", "末脚", _finish_kick, "近3走の上がり3F順位の平均（小さいほど上）"),
    ("stable", "安定感", _consistency, "近3走の平均着順位置とブレの少なさ"),
    ("apt", "コース適性", _aptitude, "同競馬場・同距離・同距離帯での複勝率"),
    ("team", "騎手・厩舎", _team, "騎手(70%)と調教師(30%)の平滑化勝率"),
)
FORM_LEVELS = (("絶好調", 0.9), ("好調", 0.65), ("普通", 0.35), ("不調", 0.1), ("絶不調", 0.0))


@dataclass
class Param:
    key: str
    label: str
    grade: str | None
    pct: float | None  # 0..1 percentile within the race
    raw: float | None
    help: str


def grade_for(pct: float | None) -> str | None:
    if pct is None:
        return None
    for grade, cut in GRADE_CUTS:
        if pct >= cut:
            return grade
    return "F"


class Percentiles:
    def __init__(self, values: list[float]) -> None:
        self.values = sorted(values)

    def __call__(self, value: float | None) -> float | None:
        if value is None or not self.values:
            return None
        n = len(self.values)
        if n == 1:
            return 0.5
        lo = bisect_left(self.values, value)
        hi = bisect_right(self.values, value)
        return ((lo + hi - 1) / 2) / (n - 1)


def build_scales(rows: list[dict]) -> dict[str, Percentiles]:
    scales = {}
    for key, _, fn, _ in PARAMS:
        scales[key] = Percentiles([v for v in (fn(r) for r in rows) if v is not None])
    scales["form"] = Percentiles([v for v in (_form(r) for r in rows) if v is not None])
    return scales


def params_for(row: dict, scales: dict[str, Percentiles]) -> list[Param]:
    out = []
    for key, label, fn, help_text in PARAMS:
        raw = fn(row)
        pct = scales[key](raw)
        out.append(Param(key, label, grade_for(pct), pct, raw, help_text))
    return out


def form_for(row: dict, scales: dict[str, Percentiles]) -> tuple[str, float | None]:
    """調子: percentile of the speed-figure trend (latest vs recent runs)."""
    pct = scales["form"](_form(row))
    if pct is None:
        return ("未知", None)
    for label, cut in FORM_LEVELS:
        if pct >= cut:
            return (label, pct)
    return ("絶不調", pct)
