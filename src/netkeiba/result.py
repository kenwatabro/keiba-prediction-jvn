"""Parse netkeiba race result pages (race/result.html) and odds API snapshots."""

from __future__ import annotations

import html
import json
import re
from dataclasses import dataclass


@dataclass
class ResultRow:
    rank: int | None  # None for 取消・除外・中止
    rank_text: str
    waku: int | None
    umaban: int
    horse_id: str
    name: str
    jockey: str
    time: str
    margin: str
    ninki: int | None
    odds: float | None
    last3f: float | None
    passing: list[int]
    body_weight: int | None
    weight_diff: int | None


def _strip(text: str) -> str:
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", text))).strip()


def _float(text: str) -> float | None:
    try:
        return float(text)
    except ValueError:
        return None


def is_final(page: str) -> bool:
    return "Payout_Detail_Table" in page


def parse_result(page: str) -> list[ResultRow]:
    start = page.find('id="All_Result_Table"')
    if start < 0:
        return []
    end = page.find("</table>", start)
    table = page[start:end]
    rows: list[ResultRow] = []
    for row in re.findall(r'<tr\s+class="[^"]*HorseList[^"]*"[^>]*>(.*?)</tr>', table, flags=re.DOTALL):
        cells = re.findall(r"<td([^>]*)>(.*?)</td>", row, flags=re.DOTALL)
        if len(cells) < 15:
            continue
        texts = [_strip(body) for _, body in cells]
        horse = re.search(r"horse/(\d+)", cells[3][1])
        waku = re.search(r"Waku(\d)", cells[1][0])
        weight = re.match(r"(\d+)\s*\(([+-]?\d+)\)", texts[14])
        rank_text = texts[0]
        rows.append(
            ResultRow(
                rank=int(rank_text) if rank_text.isdigit() else None,
                rank_text=rank_text,
                waku=int(waku.group(1)) if waku else None,
                umaban=int(texts[2]),
                horse_id=horse.group(1) if horse else "",
                name=texts[3],
                jockey=texts[6],
                time=texts[7],
                margin=texts[8],
                ninki=int(texts[9]) if texts[9].isdigit() else None,
                odds=_float(texts[10]),
                last3f=_float(texts[11]),
                passing=[int(x) for x in texts[12].split("-") if x.isdigit()],
                body_weight=int(weight.group(1)) if weight else None,
                weight_diff=int(weight.group(2)) if weight else None,
            )
        )
    return rows


def parse_win_odds(payload: str) -> dict[int, tuple[float | None, int | None]]:
    """Return {umaban: (win odds, popularity)} from api_get_jra_odds type=1 JSON."""
    try:
        data = json.loads(payload)
    except json.JSONDecodeError:
        return {}
    odds = ((data.get("data") or {}).get("odds") or {}).get("1") or {}
    out: dict[int, tuple[float | None, int | None]] = {}
    for umaban, values in odds.items():
        if not str(umaban).isdigit() or not values:
            continue
        win = _float(values[0])
        ninki = int(values[2]) if len(values) > 2 and str(values[2]).isdigit() else None
        out[int(umaban)] = (win if win and win > 0 else None, ninki)
    return out


@dataclass
class RaceLaps:
    """The race's official furlong splits (the leader's), from the ラップタイム table."""

    pace: str  # netkeiba's pace call: S / M / H, "" when absent
    segments: list[str]  # column headings: "200m", "400m", ... (first one can be "100m" etc.)
    laps: list[float]  # sectional seconds per segment

    @property
    def total(self) -> float:
        return round(sum(self.laps), 1)

    def split(self, metres: int, last: bool) -> float | None:
        """Time of the first/last `metres` when the segments line up with it (200m each)."""
        n = metres // 200
        if len(self.laps) < n or any(not s.endswith("m") for s in self.segments):
            return None
        dists = [int(s[:-1]) for s in self.segments]
        widths = [b - a for a, b in zip([0] + dists, dists)]
        part = widths[-n:] if last else widths[:n]
        if any(w != 200 for w in part):
            return None
        return round(sum(self.laps[-n:] if last else self.laps[:n]), 1)


def parse_laps(page: str) -> RaceLaps | None:
    start = page.find("Race_HaronTime")
    if start < 0:
        return None
    end = page.find("</table>", start)
    table = page[start:end]
    segments = [_strip(x) for x in re.findall(r"<th[^>]*>(.*?)</th>", table, flags=re.DOTALL)]
    rows = re.findall(r'<tr class="HaronTime">(.*?)</tr>', table, flags=re.DOTALL)
    if not segments or len(rows) < 2:
        return None
    laps = [_float(_strip(x)) for x in re.findall(r"<td[^>]*>(.*?)</td>", rows[1], flags=re.DOTALL)]
    if len(laps) != len(segments) or any(x is None for x in laps):
        return None
    pace = re.search(r'RapPace_Title">\s*ペース:\s*<span>([^<]*)</span>', page)
    return RaceLaps(pace=pace.group(1).strip() if pace else "", segments=segments, laps=[float(x) for x in laps])


def parse_corners(page: str) -> dict[int, str]:
    """{corner number: netkeiba's passing-order notation}, only corners the race runs through."""
    start = page.find("Corner_Num")
    if start < 0:
        return {}
    table = page[start:page.find("</table>", start)]
    out: dict[int, str] = {}
    for num, body in re.findall(r"<th><strong>(\d)</strong>コーナー</th>\s*<td>(.*?)</td>", table, flags=re.DOTALL):
        text = re.sub(r"\s+", "", html.unescape(re.sub(r"<[^>]+>", "", body)))
        if text:
            out[int(num)] = text
    return out
