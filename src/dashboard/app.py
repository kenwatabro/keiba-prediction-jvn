"""競馬ダッシュボード: AI の予想印・ステータス・展開予想をゲーム風に見る画面。

起動: venv/bin/uvicorn dashboard.app:app --app-dir src --host 127.0.0.1 --port 8772
外からは Tailscale(`tailscale serve`)で自分の端末にだけ公開する(docs/dashboard.md)。
ファイルは読むだけ。構成は ~/projects/market_monitoring_revise の mm.web にならった。
"""

from __future__ import annotations

from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from dashboard import data as D
from dashboard import ranks as R

JST = ZoneInfo("Asia/Tokyo")
HERE = Path(__file__).parent

app = FastAPI(title="競馬AIダッシュボード")
app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")
tpl = Jinja2Templates(directory=HERE / "templates")

TABS = [
    ("today", "/", "レース"),
    ("jockeys", "/jockeys", "騎手"),
    ("history", "/history", "成績"),
    ("review", "/review", "振り返り"),
    ("guide", "/guide", "見かた"),
]


def pct(v: Any, digits: int = 0) -> str:
    return "—" if v is None else f"{float(v) * 100:.{digits}f}%"


def num(v: Any, digits: int = 1) -> str:
    return "—" if v is None else f"{float(v):,.{digits}f}"


def signed(v: Any) -> str:
    return "—" if v is None else f"{int(v):+d}"


def jdate(d: date) -> str:
    return f"{d.month}/{d.day}({'月火水木金土日'[d.weekday()]})"


tpl.env.filters.update(pct=pct, num=num, signed=signed, jdate=jdate)
tpl.env.globals.update(TABS=TABS, PARAMS=R.PARAMS, FORM_LEVELS=[label for label, _ in R.FORM_LEVELS])


def now() -> datetime:
    return datetime.now(JST)


def pick_day(requested: str | None) -> date:
    if requested:
        try:
            return datetime.strptime(requested.replace("-", ""), "%Y%m%d").date()
        except ValueError as exc:
            raise HTTPException(404, "日付は YYYY-MM-DD") from exc
    days = D.available_days()
    today = now().date()
    upcoming = [d for d in days if d >= today]
    if upcoming:
        return min(upcoming)
    return days[0] if days else today


def render(request: Request, name: str, tab: str, **ctx: Any) -> HTMLResponse:
    return tpl.TemplateResponse(request, name, {"tab": tab, "now": now(), "days": D.available_days(), **ctx})


def race_state(race: D.Race, at: datetime) -> str:
    if race.finished:
        return "確定"
    if race.post_time:
        hh, mm = map(int, race.post_time.split(":"))
        post = at.replace(hour=hh, minute=mm, second=0, microsecond=0)
        if at >= post:
            return "発走済"
        minutes = int((post - at).total_seconds() // 60)
        if minutes <= 60:
            return f"あと{minutes}分"
    return "発走前"


def missing_weekend_packages(at: datetime) -> list[date]:
    """Weekend days still ahead (from Friday 18:00 on) that no package covers. The AI predicts a
    race day only from the Friday package; when it is late the race-day jobs start on arrival
    (jra-package-arrival.path), so this only tells the reader why marks are missing."""
    today_ = at.date()
    weekday = today_.weekday()  # Mon=0
    if weekday == 4 and at.hour >= 18:
        ahead = [today_ + timedelta(days=1), today_ + timedelta(days=2)]
    elif weekday == 5:
        ahead = [today_, today_ + timedelta(days=1)]
    elif weekday == 6:
        ahead = [today_]
    else:
        return []
    return [d for d in ahead if D.package_for(d) is None]


@app.get("/", response_class=HTMLResponse)
def today(request: Request, d: str | None = None) -> HTMLResponse:
    day = D.load_day(pick_day(d))
    at = now()
    is_today = day.day == at.date()
    states = {r.race_key: (race_state(r, at) if is_today else ("確定" if r.finished else "")) for r in day.races}
    next_race = next((r for r in day.races if is_today and states[r.race_key] not in ("確定", "発走済")), None)
    # Timetable: one row per race number, one column per venue, so any race is one look away.
    grid = {(r.venue, r.race_num): r for r in day.races}
    race_nums = sorted({r.race_num for r in day.races})
    return render(
        request, "day.html", "today", day=day, score=D.score_day(day), states=states, next_race=next_race,
        grid=grid, race_nums=race_nums, missing_packages=missing_weekend_packages(at),
    )


@app.get("/race/{race_key}", response_class=HTMLResponse)
def race(request: Request, race_key: str) -> HTMLResponse:
    if not race_key.isdigit() or len(race_key) != 16:
        raise HTTPException(404, "RaceKey は 16 桁")
    day_value = datetime.strptime(race_key[:8], "%Y%m%d").date()
    day = D.load_day(day_value)
    current = next((r for r in day.races if r.race_key == race_key), None)
    if current is None:
        raise HTTPException(404, "このレースのデータがありません")
    same_venue = day.by_venue(current.venue)
    # The same race number at the other venues, for jumping across without going back.
    other_venues = [
        (v, next((r for r in day.by_venue(v) if r.race_num == current.race_num), None) or (day.by_venue(v) or [None])[0])
        for v in day.venues
    ]
    idx = next((i for i, r in enumerate(same_venue) if r.race_key == race_key), -1)
    prev_race = same_venue[idx - 1] if idx > 0 else None
    next_race = same_venue[idx + 1] if 0 <= idx < len(same_venue) - 1 else None
    return render(
        request,
        "race.html",
        "today",
        day=day,
        race=current,
        same_venue=same_venue,
        prev_race=prev_race,
        next_race=next_race,
        other_venues=other_venues,
    )


@app.get("/jockeys", response_class=HTMLResponse)
def jockeys(request: Request, d: str | None = None) -> HTMLResponse:
    day = D.load_day(pick_day(d))
    return render(request, "jockeys.html", "jockeys", day=day, lines=D.jockeys_of(day))


@app.get("/history", response_class=HTMLResponse)
def history(request: Request) -> HTMLResponse:
    rows = []
    total = D.Score()
    for d in D.available_days()[:60]:
        day = D.load_day(d)
        if not day.races:
            continue
        score = D.score_day(day)
        rows.append((day, score))
        for attr in ("races", "settled", "win", "top3", "stake", "top3_box_hit", "after_post"):
            setattr(total, attr, getattr(total, attr) + getattr(score, attr))
        total.payout += score.payout
    return render(request, "history.html", "history", rows=rows, total=total)


@app.get("/review", response_class=HTMLResponse)
def review(request: Request, w: str | None = None) -> HTMLResponse:
    """Weekly review and Claude's introspection memo, as written by the Monday job (read-only)."""
    base = D.DATA / "reviews"
    weeks = sorted((p.name for p in base.glob("*") if (p / "review.md").exists()), reverse=True) if base.exists() else []
    week = w if w in weeks else (weeks[0] if weeks else None)

    def text(path: Path) -> str:
        return path.read_text(encoding="utf-8") if path.exists() else ""

    folder = base / week if week else None
    return render(
        request, "review.html", "review", weeks=weeks, week=week,
        review_md=text(folder / "review.md") if folder else "",
        introspection_md=text(folder / "introspection.md") if folder else "",
        lessons_md=text(base / "lessons.md"),
    )


@app.get("/guide", response_class=HTMLResponse)
def guide(request: Request) -> HTMLResponse:
    return render(request, "guide.html", "guide")


@app.get("/healthz")
def healthz() -> dict[str, str]:
    return {"status": "ok"}


# Muse(HANA スペース)向けの JSON(dashboard/muse_api.py)
from dashboard.muse_api import router as _muse_router  # noqa: E402

app.include_router(_muse_router)
