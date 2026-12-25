"""Read hand-copied 競馬ブック 調教 notes (one Markdown file per day and venue).

The notes are copied by hand from 競馬ブックSmart and saved as
data/keibabook_chokyo/<anything>.md. Each file looks like:

    # 競馬ブック調教データ 2026-12-26 阪神
    ## 1R 2歳未勝利 ダ1200
    - メイショウエポワス「攻め軽めも順調」→ 12/24栗P良 馬なり余力 14.0
    - ジューンエアロ「攻め軽めも順調」→ 12/23栗CW良 馬なり余力 88.9-72.4-56.7-40.4-12.4 [8]
    - テイエムパイロット「連闘のため中間軽め」→ 直前分の追い切り表示なし（表示は（前回）のみ: 12/16栗CW稍 G前仕掛け 88.4-71.4-54.4-37.9-11.6 [9]）

Times are cumulative from the longest distance down to the last furlong, as the
page prints them. The bracketed number is the lane the page shows.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date

ARROWS = {"↗": "up", "↑": "up", "→": "flat", "↘": "down", "↓": "down"}

_TITLE = re.compile(r"^#\s+競馬ブック調教データ\s+(\d{4})-(\d{2})-(\d{2})\s+(\S+)")
_RACE = re.compile(r"^##\s+(\d{1,2})R\b")
_HORSE = re.compile(r"^[-*]\s+(?P<name>[^「]+)「(?P<comment>[^」]*)」\s*(?P<arrow>[↗↑→↘↓])\s*(?P<rest>.*)$")
_WORK = re.compile(
    r"(?P<md>\d{1,2}/\d{1,2})\s*(?P<place>[美栗][^\s良稍重不]*?)(?P<going>良|稍重|稍|重|不良|不)\s+"
    r"(?P<effort>\S+)"
    r"(?:\s+(?P<count>\d+)回)?"
    r"\s+(?:(?P<from>\d+)F)?(?P<times>\d+\.\d(?:-\d+\.\d)*)"
    r"(?:\s*[\[［](?P<lane>\d+)[\]］])?"
)


@dataclass
class Workout:
    month_day: str
    place: str  # 栗CW, 栗坂, 美W, 栗P, ...
    going: str
    effort: str  # 馬なり余力, 一杯に追う, ...
    times: list[float]
    lane: int | None = None
    count: int | None = None  # how many runs up the slope (坂路), when shown
    from_furlongs: int | None = None  # an explicit "7F" prefix

    @property
    def last_1f(self) -> float | None:
        return self.times[-1] if self.times else None

    @property
    def text(self) -> str:
        head = f"{self.month_day}{self.place}{self.going} {self.effort}"
        times = (f"{self.from_furlongs}F" if self.from_furlongs else "") + "-".join(f"{t:.1f}" for t in self.times)
        lane = f" [{self.lane}]" if self.lane is not None else ""
        return f"{head} {times}{lane}"


@dataclass
class HorseChokyo:
    name: str
    comment: str
    arrow: str  # up / flat / down
    work: Workout | None
    previous_only: bool = False  # the page showed no new work, only the previous one (e.g. 連闘)
    note: str = ""


@dataclass
class ChokyoSheet:
    day: date
    venue: str
    races: dict[int, dict[str, HorseChokyo]] = field(default_factory=dict)


def parse_work(text: str) -> Workout | None:
    m = _WORK.search(text)
    if not m:
        return None
    return Workout(
        month_day=m["md"],
        place=m["place"],
        going=m["going"],
        effort=m["effort"],
        times=[float(t) for t in m["times"].split("-")],
        lane=int(m["lane"]) if m["lane"] else None,
        count=int(m["count"]) if m["count"] else None,
        from_furlongs=int(m["from"]) if m["from"] else None,
    )


def normalise_name(name: str) -> str:
    return re.sub(r"\s+", "", name).strip()


def parse_sheet(text: str) -> ChokyoSheet | None:
    sheet: ChokyoSheet | None = None
    race: int | None = None
    for raw in text.splitlines():
        line = raw.replace("\\", "").strip()
        if sheet is None:
            m = _TITLE.match(line)
            if m:
                sheet = ChokyoSheet(date(int(m[1]), int(m[2]), int(m[3])), m[4])
            continue
        m = _RACE.match(line)
        if m:
            race = int(m[1])
            sheet.races.setdefault(race, {})
            continue
        if race is None:
            continue
        m = _HORSE.match(line)
        if not m:
            continue
        rest = m["rest"]
        previous_only = "前回" in rest and "表示なし" in rest
        horse = HorseChokyo(
            name=normalise_name(m["name"]),
            comment=m["comment"],
            arrow=ARROWS[m["arrow"]],
            work=parse_work(rest),
            previous_only=previous_only,
            note="直前の追い切りなし（前回分）" if previous_only else "",
        )
        sheet.races[race][horse.name] = horse
    return sheet
