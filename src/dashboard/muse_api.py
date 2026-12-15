"""Muse(HANA スペース)向けの JSON。画面と同じ data.py を使う。ファイルは読むだけ。

GET /api/muse → muse-organize/bridge 経由で Muse に渡る(ブリッジ側でトークン認証)。
"""

from __future__ import annotations

from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

from fastapi import APIRouter

from dashboard import data as D

JST = ZoneInfo("Asia/Tokyo")
router = APIRouter()


def _score(s: D.Score) -> dict[str, Any]:
    return {
        "races": s.races,
        "settled": s.settled,
        "win": s.win,
        "top3": s.top3,
        "win_rate": s.win_rate,
        "top3_rate": s.top3_rate,
        "roi": s.roi,
        "stake": s.stake,
        "payout": round(s.payout),
        "winner_in_ai_top3": s.top3_box_hit,
    }


def _race(r: D.Race, state: str) -> dict[str, Any]:
    top3 = [x for x in r.by_ai if not x.cancelled][:3]
    win = r.winner
    return {
        "label": r.label,
        "venue": r.venue,
        "race_num": r.race_num,
        "post_time": r.post_time,
        "name": r.name,
        "grade": r.grade,
        "course": f"{r.surface}{r.distance}m" if r.distance else r.surface,
        "state": state,
        "ai": [
            {"mark": x.mark, "umaban": x.umaban, "name": x.name, "prob": x.prob, "odds": x.odds, "ninki": x.ninki}
            for x in top3
        ],
        "winner": win and {"umaban": win.umaban, "name": win.name, "ai_rank": win.ai_rank},
        "ai_top_result": r.top.result.rank if r.top and r.top.result else None,
    }


@router.get("/api/muse")
def muse() -> dict[str, Any]:
    from dashboard.app import pick_day, race_state  # 循環 import を避ける

    at = datetime.now(JST)
    day = D.load_day(pick_day(None))
    is_today = day.day == at.date()
    states = {r.race_key: (race_state(r, at) if is_today else ("確定" if r.finished else "")) for r in day.races}
    upcoming = [r for r in day.races if is_today and states[r.race_key] not in ("確定", "発走済")]
    nxt = min(upcoming, key=lambda r: r.post_time or "99:99", default=None)

    days, total = [], D.Score()
    for d in D.available_days()[:60]:
        dd = D.load_day(d)
        if not dd.races:
            continue
        s = D.score_day(dd)
        if s.settled:
            days.append({"date": d, "venues": dd.venues, **_score(s)})
        for attr in ("races", "settled", "win", "top3", "stake", "top3_box_hit"):
            setattr(total, attr, getattr(total, attr) + getattr(s, attr))
        total.payout += s.payout

    return {
        "generated_at": at.isoformat(timespec="seconds"),
        "day": {
            "date": day.day,
            "is_today": is_today,
            "venues": day.venues,
            "race_count": len(day.races),
            "score": _score(D.score_day(day)),
            "next_race": nxt and _race(nxt, states[nxt.race_key]),
            "races": [_race(r, states[r.race_key]) for r in day.races],
        },
        "total": _score(total),
        "recent_days": days[:10],
        "available_days": D.available_days()[:10],
        "notes": "◎=AIの1番手。成績は◎を単勝100円で買った場合の記録。比率は 0.01 = 1%。",
    }
