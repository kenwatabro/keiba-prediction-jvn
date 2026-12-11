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
