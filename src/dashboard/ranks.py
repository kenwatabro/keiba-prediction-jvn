"""Game-style status ranks (S〜F) for runners.

Each parameter is a column the Friday package already carries; the rank is the
runner's percentile among all runners of the same day, so S means "top 5% today",
not an absolute level. Runners without the underlying history get no rank.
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
    return _f(row, "Last3MaxSpeedFig") if _f(row, "Last3MaxSpeedFig") is not None else _f(row, "BestSpeedFigBefore")


def _finish_kick(row: dict) -> float | None:
    rank = _f(row, "Last3MeanHaronL3Rank")
    return -rank if rank is not None and _starts(row) > 0 else None


def _record(row: dict) -> float | None:
    return _f(row, "HorseElo") if _starts(row) > 0 else None


def _consistency(row: dict) -> float | None:
    return _f(row, "HorseTop3RateBefore") if _starts(row) > 0 else None


def _aptitude(row: dict) -> float | None:
    """Top-3 rate at today's venue and distance, shrunk toward 25% with two pseudo-starts."""
    pairs = [
        (_f(row, "HorseSameDistanceStartsBefore") or 0.0, _f(row, "HorseSameDistanceTop3RateBefore") or 0.0),
        (_f(row, "HorseSameVenueStartsBefore") or 0.0, _f(row, "HorseSameVenueTop3RateBefore") or 0.0),
    ]
    starts = sum(n for n, _ in pairs)
    if starts <= 0:
        return None
    return (sum(n * r for n, r in pairs) + 0.25 * 2) / (starts + 2)


def _form(row: dict) -> float | None:
    return _f(row, "SpeedFigTrend") if _starts(row) >= 2 else None


PARAMS: tuple[tuple[str, str, Callable[[dict], float | None], str], ...] = (
    ("speed", "スピード", _speed, "近3走の最高スピード指数"),
    ("kick", "末脚", _finish_kick, "近3走の上がり3F順位の平均(小さいほど上)"),
    ("record", "実績", _record, "Elo レーティング"),
    ("stable", "安定感", _consistency, "通算の複勝率"),
    ("apt", "コース適性", _aptitude, "同じ距離・同じ競馬場での複勝率"),
    ("jockey", "騎手", lambda r: _f(r, "JockeyWinRateSmoothBefore"), "騎手の勝率(平滑化)"),
    ("trainer", "厩舎", lambda r: _f(r, "TrainerWinRateSmoothBefore"), "調教師の勝率(平滑化)"),
)
FORM_LEVELS = (("絶好調", 0.9), ("好調", 0.65), ("普通", 0.35), ("不調", 0.1), ("絶不調", 0.0))


@dataclass
class Param:
    key: str
    label: str
    grade: str | None
    pct: float | None  # 0..1 percentile among the day's runners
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
