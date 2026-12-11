"""Parse netkeiba's past-five-runs entry page (race/shutuba_past.html).

The page is free and shows, per runner, netkeiba's running-style label
(逃/先/差/追), the pedigree line, and the last five runs with corner passing
positions, last-3F time and body weight. The dashboard uses it for the
running-style / pace view; nothing here feeds the prediction model.
"""

from __future__ import annotations

import html
import re
from dataclasses import dataclass, field


@dataclass
class PastRun:
    date: str  # YYYY-MM-DD
    venue: str
    finish: int | None  # None for 中止・除外・取消
    race_name: str
    surface: str  # 芝 / ダ / 障
    distance: int | None
    time: str
    baba: str
    field_size: int | None
    umaban: int | None
    ninki: int | None
    jockey: str
    passing: list[int]
    last3f: float | None
    body_weight: int | None
    weight_diff: int | None

    @property
    def first_corner_pct(self) -> float | None:
        """Position at the first recorded corner, as a share of the field (0 = front)."""
        if not self.passing or not self.field_size or self.field_size <= 1:
            return None
        return (self.passing[0] - 1) / (self.field_size - 1)


@dataclass
class PastHorse:
    umaban: int
    waku: int | None
    horse_id: str
    name: str
    sire: str
    dam: str
    damsire: str
    style_label: str  # 逃 / 先 / 差 / 追 / ""
    interval: str  # 例 "中1週"
    jockey: str
    runs: list[PastRun] = field(default_factory=list)


def _strip(text: str) -> str:
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", text))).strip()


def _int(text: str | None) -> int | None:
    if text is None:
        return None
    match = re.search(r"-?\d+", text)
    return int(match.group(0)) if match else None


def _div(cls: str, block: str) -> str | None:
    match = re.search(rf'<div class="{cls}[^"]*">(.*?)</div>', block, flags=re.DOTALL)
    return match.group(1) if match else None


def parse_past_run(block: str) -> PastRun | None:
    data01 = _div("Data01", block)
    if data01 is None:
        return None
    spans = re.findall(r"<span[^>]*>(.*?)</span>", data01, flags=re.DOTALL)
    date_venue = _strip(spans[0]) if spans else ""
    match = re.match(r"(\d{4})\.(\d{2})\.(\d{2})\s*(\S*)", date_venue)
    if not match:
        return None
    finish_text = _strip(spans[1]) if len(spans) > 1 else ""
    data05 = _strip(_div("Data05", block) or "")
    course = re.match(r"(芝|ダ|障)(\d+)\s*(\S*)\s*(\S*)", data05)
    data03 = _strip(_div("Data03", block) or "")
    d03 = re.match(r"(\d+)頭\s*(\d+)番\s*(\d+)人\s*(.*?)\s*[\d.]+$", data03)
    data06 = _strip(_div("Data06", block) or "")
    d06 = re.match(r"([\d-]*)\s*\(([\d.]+)\)\s*(\d+)?\(?([+-]?\d+)?\)?", data06)
    passing = [int(x) for x in d06.group(1).split("-") if x] if d06 and d06.group(1) else []
    return PastRun(
        date=f"{match.group(1)}-{match.group(2)}-{match.group(3)}",
        venue=match.group(4),
        finish=int(finish_text) if finish_text.isdigit() else None,
        race_name=_strip(_div("Data02", block) or ""),
        surface=course.group(1) if course else "",
        distance=int(course.group(2)) if course else None,
        time=course.group(3) if course else "",
        baba=course.group(4) if course else "",
        field_size=int(d03.group(1)) if d03 else None,
        umaban=int(d03.group(2)) if d03 else None,
        ninki=int(d03.group(3)) if d03 else None,
        jockey=d03.group(4) if d03 else "",
        passing=passing,
        last3f=float(d06.group(2)) if d06 else None,
        body_weight=int(d06.group(3)) if d06 and d06.group(3) else None,
        weight_diff=int(d06.group(4)) if d06 and d06.group(4) else None,
    )


def parse_past_horse(row: str) -> PastHorse | None:
    umaban_match = re.search(r'<td class="Waku\d*">\s*\d+\s*</td>\s*<td class="Waku">\s*(\d+)\s*</td>', row)
    if not umaban_match:
        return None
    waku_match = re.search(r'<td class="Waku(\d)">', row)
    horse_match = re.search(r'db\.netkeiba\.com/horse/(\d+)"[^>]*>\s*(.*?)</a>', row, flags=re.DOTALL)
    style = re.search(r'<span class="kyakusitu">(.*?)</span>\s*([^<]*)', row, flags=re.DOTALL)
    jockey = re.search(r'db\.netkeiba\.com/jockey/[^"]*"[^>]*>(.*?)</a>', row, flags=re.DOTALL)
    runs = []
    for cell in re.findall(r'<td class="Past[^"]*"[^>]*>(.*?)</td>', row, flags=re.DOTALL):
        run = parse_past_run(cell)
        if run is not None:
            runs.append(run)
    return PastHorse(
        umaban=int(umaban_match.group(1)),
        waku=int(waku_match.group(1)) if waku_match else None,
        horse_id=horse_match.group(1) if horse_match else "",
        name=_strip(horse_match.group(2)) if horse_match else "",
        sire=_strip(_div("Horse01", row) or ""),
        dam=_strip(_div("Horse03", row) or ""),
        damsire=_strip(_div("Horse04", row) or "").strip("()"),
        style_label=_strip(style.group(1)) if style else "",
        interval=_strip(style.group(2)) if style else "",
        jockey=_strip(jockey.group(1)) if jockey else "",
        runs=runs,
    )


def parse_shutuba_past(page: str) -> list[PastHorse]:
    rows = re.findall(r'<tr\s+class="HorseList[^"]*"[^>]*>(.*?)</tr>', page, flags=re.DOTALL)
    horses = [horse for horse in (parse_past_horse(row) for row in rows) if horse is not None]
    return sorted(horses, key=lambda horse: horse.umaban)
