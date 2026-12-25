"""Assemble a race day for the dashboard from files the automation already writes.

Read-only. Sources, all under the project's data/ folder:
- packages/*/prediction_base_weekend.csv: the Friday card and history features (JV-Link).
- raceday/YYYYMMDD/output/predictions_*_<RaceKey>.csv: the pre-race prediction with body weights.
- raceday/YYYYMMDD/preview/predictions_YYYYMMDD.csv: the morning provisional prediction.
- netkeiba_archive/YYYYMMDD/<race_id>/: shutuba / past / odds / result snapshots.
"""

from __future__ import annotations

import csv
import html
import os
import re
from dataclasses import dataclass, field
from datetime import date, datetime
from functools import lru_cache
from pathlib import Path
from typing import Any

from netkeiba.past import PastHorse, parse_shutuba_past
import json

from netkeiba.result import RaceLaps, ResultRow, is_final, parse_laps, parse_result, parse_win_odds
from netkeiba.shutuba import parse_shutuba
from keibabook.chokyo import HorseChokyo, normalise_name, parse_sheet

from dashboard import pace as P
from dashboard import ranks as R

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ROOT = Path(os.environ.get("KEIBA_ROOT", PROJECT_ROOT))
DATA = ROOT / "data"

JYO = {"01": "札幌", "02": "函館", "03": "福島", "04": "新潟", "05": "東京", "06": "中山", "07": "中京", "08": "京都", "09": "阪神", "10": "小倉"}
GRADE_LABEL = {"A": "G1", "B": "G2", "C": "G3", "D": "重賞", "F": "J・G1", "G": "J・G2", "H": "J・G3", "L": "L"}
MARKS = {1: "◎", 2: "○", 3: "▲", 4: "△", 5: "☆"}
SEX = {"1": "牡", "2": "牝", "3": "セ"}


def surface_of(track_cd: Any) -> str:
    try:
        code = int(float(track_cd))
    except (TypeError, ValueError):
        return ""
    if 10 <= code <= 22:
        return "芝"
    if 23 <= code <= 29:
        return "ダ"
    if code >= 51:
        return "障"
    return ""


def race_id_of(race_key: str) -> str:
    return race_key[:4] + race_key[8:16]


def _float(value: Any) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if out == out else None


# ---------------------------------------------------------------------------
# File access with (path, mtime) caching
# ---------------------------------------------------------------------------
def _mtime(path: Path) -> int:
    try:
        return path.stat().st_mtime_ns
    except OSError:
        return 0


@lru_cache(maxsize=64)
def _read_csv_cached(path: str, mtime: int) -> list[dict[str, str]]:
    with open(path, encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def read_csv(path: Path) -> list[dict[str, str]]:
    return _read_csv_cached(str(path), _mtime(path)) if path.exists() else []


@lru_cache(maxsize=512)
def _read_text_cached(path: str, mtime: int) -> str:
    return Path(path).read_text(encoding="utf-8", errors="replace")


def read_text(path: Path) -> str:
    return _read_text_cached(str(path), _mtime(path))


def latest(directory: Path, pattern: str) -> Path | None:
    files = [p for p in directory.glob(pattern) if p.is_file()]
    return max(files, key=_mtime) if files else None


# ---------------------------------------------------------------------------
# Locating inputs for a day
# ---------------------------------------------------------------------------
def package_for(day: date) -> Path | None:
    """The newest unpacked package whose RaceKeys include this date."""
    prefix = day.strftime("%Y%m%d")
    found = []
    for keys_file in (DATA / "packages").glob("*/racekeys_weekend.txt"):
        text = read_text(keys_file)
        if any(line.startswith(prefix) for line in text.split()):
            found.append(keys_file.parent)
    return max(found, key=lambda p: _mtime(p / "prediction_base_weekend.csv")) if found else None


def _has_races(day_dir: Path) -> bool:
    """A dated folder belongs to a JRA race day only if it holds predictions or per-race pages.
    The collector makes a folder every morning (with just the race list), race or not."""
    if any(day_dir.glob("output/predictions_*.csv")) or any(day_dir.glob("preview/predictions_*.csv")):
        return True
    return any(p.is_dir() and re.fullmatch(r"\d{12}", p.name) for p in day_dir.iterdir())


def available_days() -> list[date]:
    """JRA race days, newest first."""
    names: set[str] = set()
    for base in (DATA / "raceday", DATA / "netkeiba_archive"):
        if base.exists():
            names.update(
                p.name for p in base.iterdir() if p.is_dir() and re.fullmatch(r"\d{8}", p.name) and _has_races(p)
            )
    for keys_file in (DATA / "packages").glob("*/racekeys_weekend.txt"):
        names.update(line[:8] for line in read_text(keys_file).split() if re.fullmatch(r"\d{16}", line))
    return sorted((datetime.strptime(n, "%Y%m%d").date() for n in names), reverse=True)


AFTER_POST = "事後"


def _parse_ts(value: Any) -> datetime | None:
    try:
        out = datetime.fromisoformat(str(value).strip())
    except (TypeError, ValueError):
        return None
    return out.replace(tzinfo=None) if out.tzinfo else out


def _monitor_as_of(path: Path) -> datetime | None:
    """data_as_of of a prediction_monitor JSON: when the prediction script ran."""
    if not path.exists():
        return None
    match = re.search(r'"data_as_of":\s*"([^"]+)"', read_text(path))
    return _parse_ts(match.group(1)) if match else None


def made_after_post(rows: list[dict[str, str]], fallback: datetime | None = None) -> bool:
    """The prediction was made at or after post time, so the odds it used are (near) final.
    LiveOddsFetchedAt is when the prediction script read the odds, i.e. when it ran (JST); older
    files without it fall back to the monitor's data_as_of."""
    if not rows:
        return False
    made = [t for t in (_parse_ts(r.get("LiveOddsFetchedAt")) for r in rows) if t] or ([fallback] if fallback else [])
    try:
        hhmm = int(float(rows[0].get("HassoTime") or ""))
        post = datetime.strptime(rows[0].get("RaceDate", ""), "%Y-%m-%d").replace(hour=hhmm // 100, minute=hhmm % 100)
    except (TypeError, ValueError):
        return False
    return bool(made) and max(made) >= post


def predictions_for(day: date) -> tuple[dict[str, list[dict[str, str]]], dict[str, str]]:
    """RaceKey -> prediction rows, and RaceKey -> stage: "直前", "朝の暫定", or "事後" when the
    prediction was made after post time (a late package; it saw the final odds)."""
    stamp = day.strftime("%Y%m%d")
    by_race: dict[str, list[dict[str, str]]] = {}
    stage: dict[str, str] = {}
    made_at: dict[str, datetime | None] = {}
    preview_dir = DATA / "raceday" / stamp / "preview"
    preview_as_of = _monitor_as_of(preview_dir / f"prediction_monitor_{stamp}.json")
    for row in read_csv(preview_dir / f"predictions_{stamp}.csv"):
        by_race.setdefault(row["RaceKey"], []).append(row)
        stage[row["RaceKey"]] = "朝の暫定"
        made_at[row["RaceKey"]] = preview_as_of
    output_dir = DATA / "raceday" / stamp / "output"
    if output_dir.exists():
        for path in output_dir.glob(f"predictions_{stamp}_*.csv"):
            rows = read_csv(path)
            if rows:
                key = rows[0]["RaceKey"]
                by_race[key] = rows
                stage[key] = "直前"
                made_at[key] = _monitor_as_of(output_dir / f"prediction_monitor_{stamp}_{key}.json")
    for key, rows in by_race.items():
        if made_after_post(rows, made_at.get(key)):
            stage[key] = AFTER_POST
    return by_race, stage


# ---------------------------------------------------------------------------
# View models
# ---------------------------------------------------------------------------
@dataclass
class Runner:
    umaban: int
    waku: int | None
    name: str
    horse_id: str
    sex_age: str
    futan: float | None
    jockey: str
    jockey_code: str
    trainer_code: str
    cancelled: bool = False
    weight: int | None = None
    weight_diff: int | None = None
    prob: float | None = None
    ai_rank: int | None = None
    mark: str = ""
    drivers: list[str] = field(default_factory=list)
    drags: list[str] = field(default_factory=list)
    odds: float | None = None
    ninki: int | None = None
    pred_odds: float | None = None  # the win odds the prediction itself used
    odds_trail: list[float] = field(default_factory=list)
    params: list[R.Param] = field(default_factory=list)
    form: str = "未知"
    form_pct: float | None = None
    style: str | None = None
    position: float | None = None
    sire: str = ""
    damsire: str = ""
    interval: str = ""
    past_runs: list[Any] = field(default_factory=list)
    result: ResultRow | None = None
    chokyo: HorseChokyo | None = None  # hand-copied 競馬ブック 調教 note, data/keibabook_chokyo/*.md
    package_row: dict[str, str] = field(default_factory=dict)

    @property
    def value(self) -> float | None:
        """Model win probability times win odds (above 1 means the odds pay more than the model's price)."""
        if self.prob is None or self.odds is None:
            return None
        return self.prob * self.odds


@dataclass
class Race:
    race_key: str
    race_id: str
    venue: str
    race_num: int
    post_time: str  # HH:MM
    name: str
    grade: str
    surface: str
    distance: int | None
    course_note: str
    baba: str
    runners: list[Runner]
    stage: str | None  # prediction stage
    pace: P.PaceCall | None = None
    formation: list[dict] = field(default_factory=list)
    finished: bool = False
    laps: RaceLaps | None = None  # the race's furlong splits, once the result page has them
    horse_laps: dict | None = None  # JRA per-horse lap sheet (GI only), data/jra_laptime/<race_id>.json

    @property
    def lap_bars(self) -> list[dict]:
        """Splits scaled for a bar chart: a faster furlong draws a taller bar."""
        if not self.laps:
            return []
        laps = self.laps.laps[1:] or self.laps.laps  # the first furlong starts from a standstill
        lo, hi = min(laps), max(laps)
        span = (hi - lo) or 1.0
        return [
            {"seg": seg, "lap": lap, "h": 0.25 + 0.75 * max(0.0, min(1.0, (hi - lap) / span)) if i else 0.2}
            for i, (seg, lap) in enumerate(zip(self.laps.segments, self.laps.laps))
        ]

    @property
    def label(self) -> str:
        return f"{self.venue}{self.race_num}R"

    @property
    def top(self) -> Runner | None:
        return next((r for r in self.runners if r.ai_rank == 1), None)

    @property
    def active_runners(self) -> list[Runner]:
        return [r for r in self.runners if not r.cancelled]

    @property
    def by_ai(self) -> list[Runner]:
        return sorted(self.runners, key=lambda r: (r.cancelled, r.ai_rank or 99, r.umaban))

    @property
    def finish_order(self) -> list[Runner]:
        return sorted((r for r in self.runners if r.result and r.result.rank), key=lambda r: (r.result.rank, r.umaban))

    @property
    def winner(self) -> Runner | None:
        return next((r for r in self.runners if r.result and r.result.rank == 1), None)


@dataclass
class Day:
    day: date
    races: list[Race]
    package: Path | None

    @property
    def venues(self) -> list[str]:
        seen: list[str] = []
        for race in self.races:
            if race.venue not in seen:
                seen.append(race.venue)
        return seen

    def by_venue(self, venue: str) -> list[Race]:
        return [r for r in self.races if r.venue == venue]


def _split_terms(text: str) -> list[str]:
    return [t.strip() for t in (text or "").split(",") if t.strip()]


def _hhmm(value: Any) -> str:
    try:
        n = int(float(value))
    except (TypeError, ValueError):
        return ""
    return f"{n // 100:02d}:{n % 100:02d}"


def _race_header(page: str) -> tuple[str, str, str]:
    name = re.search(r'<h1 class="RaceName">(.*?)</h1>', page, flags=re.DOTALL)
    data01 = re.search(r'<div class="RaceData01">(.*?)</div>', page, flags=re.DOTALL)
    text = re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", data01.group(1)))).strip() if data01 else ""
    baba = re.search(r"馬場:\s*(\S+)", text)
    course = re.search(r"\d+m\s*([^/]*)", text)
    return (
        re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", name.group(1))).strip() if name else "",
        baba.group(1) if baba else "",
        course.group(1).strip() if course else "",
    )


def _odds_trail(race_dir: Path) -> tuple[dict[int, tuple[float | None, int | None]], dict[int, list[float]]]:
    snapshots = sorted(race_dir.glob("odds_t1_*.json"), key=_mtime)
    latest_odds: dict[int, tuple[float | None, int | None]] = {}
    trail: dict[int, list[float]] = {}
    for path in snapshots:
        odds = parse_win_odds(read_text(path))
        if not odds:
            continue
        latest_odds = odds
        for umaban, (win, _) in odds.items():
            if win is not None:
                trail.setdefault(umaban, []).append(win)
    return latest_odds, trail


@lru_cache(maxsize=256)
def _parse_past_cached(path: str, mtime: int) -> list[PastHorse]:
    return parse_shutuba_past(read_text(Path(path)))


@lru_cache(maxsize=256)
def _parse_laps_cached(path: str, mtime: int) -> RaceLaps | None:
    return parse_laps(read_text(Path(path)))


def horse_laps_for(race_id: str) -> dict | None:
    path = DATA / "jra_laptime" / f"{race_id}.json"
    if not path.exists():
        return None
    try:
        return json.loads(read_text(path))
    except json.JSONDecodeError:
        return None


@lru_cache(maxsize=64)
def _parse_chokyo_cached(path: str, mtime: int):
    return parse_sheet(read_text(Path(path)))


def chokyo_for(day: date, venue: str, race_num: int) -> dict[str, HorseChokyo]:
    """調教 notes for one race keyed by horse name without spaces; a later file wins."""
    found: dict[str, HorseChokyo] = {}
    directory = DATA / "keibabook_chokyo"
    if not directory.exists():
        return found
    for path in sorted(directory.glob("*.md")):
        sheet = _parse_chokyo_cached(str(path), _mtime(path))
        if sheet and sheet.day == day and sheet.venue == venue:
            found.update(sheet.races.get(race_num, {}))
    return found


@lru_cache(maxsize=256)
def _parse_result_cached(path: str, mtime: int) -> list[ResultRow]:
    page = read_text(Path(path))
    return parse_result(page) if is_final(page) else []


def build_race(race_key: str, card_rows: list[dict[str, str]], preds: list[dict[str, str]] | None, stage: str | None, archive_day: Path, day: date) -> Race:
    race_id = race_id_of(race_key)
    race_dir = archive_day / race_id
    first = card_rows[0] if card_rows else {}

    shutuba_path = latest(race_dir, "shutuba_*.html") if race_dir.exists() else None
    past_path = latest(race_dir, "past_*.html") if race_dir.exists() else None
    result_path = latest(race_dir, "result_*.html") if race_dir.exists() else None
    shutuba = parse_shutuba(read_text(shutuba_path), race_id, day) if shutuba_path else None
    past = _parse_past_cached(str(past_path), _mtime(past_path)) if past_path else []
    results = _parse_result_cached(str(result_path), _mtime(result_path)) if result_path else []
    latest_odds, trail = _odds_trail(race_dir) if race_dir.exists() else ({}, {})

    header_page = read_text(shutuba_path) if shutuba_path else (read_text(past_path) if past_path else "")
    race_name, baba, course_note = _race_header(header_page)

    nk_by_umaban = {int(h["Umaban"]): h for h in (shutuba.horses if shutuba else [])}
    past_by_umaban = {h.umaban: h for h in past}
    pred_by_umaban = {int(float(p["Umaban"])): p for p in (preds or [])}
    result_by_umaban = {r.umaban: r for r in results}

    umabans = sorted({int(float(r["Umaban"])) for r in card_rows} | set(nk_by_umaban) | set(past_by_umaban))
    card_by_umaban = {int(float(r["Umaban"])): r for r in card_rows}
    chokyo = chokyo_for(day, JYO.get(race_id[4:6], ""), int(race_id[10:12]))
    runners: list[Runner] = []
    for umaban in umabans:
        card = card_by_umaban.get(umaban, {})
        nk = nk_by_umaban.get(umaban, {})
        ph = past_by_umaban.get(umaban)
        pred = pred_by_umaban.get(umaban)
        sex = SEX.get(str(card.get("SexCD") or nk.get("SexCD") or ""), "")
        age = card.get("Barei") or nk.get("Barei") or ""
        futan = _float(card.get("Futan") or nk.get("Futan"))
        runner = Runner(
            umaban=umaban,
            waku=int(float(card["Wakuban"])) if card.get("Wakuban") else nk.get("Wakuban") or (ph.waku if ph else None),
            name=card.get("Bamei") or nk.get("Bamei") or (ph.name if ph else ""),
            horse_id=card.get("KettoNum") or nk.get("KettoNum") or (ph.horse_id if ph else ""),
            sex_age=f"{sex}{age}",
            futan=futan / 10 if futan else None,
            jockey=nk.get("NetkeibaJockeyName") or (ph.jockey if ph else "") or "",
            jockey_code=str(card.get("KisyuCode") or nk.get("KisyuCode") or ""),
            trainer_code=str(card.get("ChokyosiCode") or nk.get("ChokyosiCode") or ""),
            cancelled=bool(nk.get("Cancelled")),
            weight=nk.get("BaTaijyu"),
            weight_diff=nk.get("ZogenSa"),
            package_row=card,
        )
        if pred:
            runner.prob = _float(pred.get("Prediction"))
            rank = _float(pred.get("PredictionRankInRace"))
            runner.ai_rank = int(rank) if rank else None
            runner.mark = MARKS.get(runner.ai_rank or 0, "")
            runner.drivers = _split_terms(pred.get("ScoreDrivers", ""))
            runner.drags = _split_terms(pred.get("ScoreDrags", ""))
            runner.pred_odds = _float(pred.get("LiveOddsDecimal")) or None
            nk_jockey = pred.get("NetkeibaJockey") or ""
            if not runner.jockey and nk_jockey and "\ufffd" not in nk_jockey:
                runner.jockey = nk_jockey
            if runner.weight is None and _float(pred.get("BaTaijyu")):
                runner.weight = int(float(pred["BaTaijyu"]))
                runner.weight_diff = int(float(pred["ZogenSa"])) if _float(pred.get("ZogenSa")) is not None else None
        if umaban in latest_odds:
            runner.odds, runner.ninki = latest_odds[umaban]
        runner.odds_trail = trail.get(umaban, [])
        if ph:
            runner.sire, runner.damsire, runner.interval = ph.sire, ph.damsire, ph.interval
            runner.past_runs = ph.runs
        runner.result = result_by_umaban.get(umaban)
        runner.chokyo = chokyo.get(normalise_name(runner.name))
        if runner.result and runner.result.rank_text in ("取消", "除外"):
            runner.cancelled = True
        runners.append(runner)

    styles = [
        P.runner_style(h.umaban, h.style_label, [run.first_corner_pct for run in h.runs])
        for h in past
        if not (nk_by_umaban.get(h.umaban, {}).get("Cancelled"))
    ]
    style_by_umaban = {s.umaban: s for s in styles}
    for runner in runners:
        s = style_by_umaban.get(runner.umaban)
        if s:
            runner.style, runner.position = s.style, s.position

    grade_cd = (first.get("GradeCD") or (shutuba.race.get("GradeCD") if shutuba else "") or "").strip()
    distance = _float(first.get("Kyori") or (shutuba.race.get("Kyori") if shutuba else None))
    return Race(
        race_key=race_key,
        race_id=race_id,
        venue=JYO.get(race_id[4:6], race_id[4:6]),
        race_num=int(race_id[10:12]),
        post_time=_hhmm(first.get("HassoTime") or (shutuba.race.get("HassoTime") if shutuba else "")),
        name=race_name,
        grade=GRADE_LABEL.get(grade_cd, ""),
        surface=surface_of(first.get("TrackCD") or (shutuba.race.get("TrackCD") if shutuba else "")),
        distance=int(distance) if distance else None,
        course_note=course_note,
        baba=baba,
        runners=runners,
        stage=stage,
        pace=P.call_pace(styles) if styles else None,
        formation=P.formation(styles),
        finished=bool(results),
        laps=_parse_laps_cached(str(result_path), _mtime(result_path)) if result_path and results else None,
        horse_laps=horse_laps_for(race_id) if results else None,
    )


@lru_cache(maxsize=8)
def _load_day_cached(day: date, signature: tuple) -> Day:
    stamp = day.strftime("%Y%m%d")
    package = package_for(day)
    card_rows = [r for r in read_csv(package / "prediction_base_weekend.csv") if r.get("RaceDate") == day.isoformat()] if package else []
    by_race_card: dict[str, list[dict[str, str]]] = {}
    for row in card_rows:
        by_race_card.setdefault(row["RaceKey"], []).append(row)
    preds, stage = predictions_for(day)
    archive_day = DATA / "netkeiba_archive" / stamp
    race_keys = set(by_race_card) | set(preds)
    if archive_day.exists():
        # Races known only to the archive (no package): RaceKey needs kaiji/nichiji from the race_id.
        for race_dir in archive_day.iterdir():
            if race_dir.is_dir() and re.fullmatch(r"\d{12}", race_dir.name):
                rid = race_dir.name
                key = rid[:4] + day.strftime("%m%d") + rid[4:]
                if key not in race_keys and any(race_dir.glob("*.html")):
                    race_keys.add(key)
    races = [
        build_race(key, by_race_card.get(key, []), preds.get(key), stage.get(key), archive_day, day)
        for key in race_keys
    ]
    races.sort(key=lambda r: (r.post_time, r.race_id))

    for race in races:
        race_rows = [r.package_row for r in race.runners if r.package_row and not r.cancelled]
        if not race_rows:
            race_rows = [r.package_row for r in race.runners if r.package_row]
        scales = R.build_scales(race_rows)
        for runner in race.runners:
            if runner.package_row:
                runner.params = R.params_for(runner.package_row, scales)
                runner.form, runner.form_pct = R.form_for(runner.package_row, scales)
    return Day(day=day, races=races, package=package)


def _signature(day: date) -> tuple:
    """Cheap fingerprint of every input of a day, so the cache refreshes when a job writes."""
    stamp = day.strftime("%Y%m%d")
    parts: list[tuple[str, int]] = []
    for base in (DATA / "raceday" / stamp, DATA / "netkeiba_archive" / stamp):
        if base.exists():
            for path in base.rglob("*"):
                if path.suffix in (".csv", ".html", ".json") and "cache" not in path.parts and path.name != "state.json":
                    parts.append((str(path), _mtime(path)))
    for keys_file in (DATA / "packages").glob("*/racekeys_weekend.txt"):
        parts.append((str(keys_file), _mtime(keys_file)))
    for note in (DATA / "keibabook_chokyo").glob("*.md"):
        parts.append((str(note), _mtime(note)))
    return tuple(sorted(parts))


def load_day(day: date) -> Day:
    return _load_day_cached(day, _signature(day))


# ---------------------------------------------------------------------------
# Scoreboards
# ---------------------------------------------------------------------------
@dataclass
class Score:
    races: int = 0
    settled: int = 0
    win: int = 0
    top3: int = 0
    stake: int = 0
    payout: float = 0.0
    top3_box_hit: int = 0  # winner was among the AI's top three
    after_post: int = 0  # predictions made after post time: shown, never scored

    @property
    def win_rate(self) -> float | None:
        return self.win / self.settled if self.settled else None

    @property
    def top3_rate(self) -> float | None:
        return self.top3 / self.settled if self.settled else None

    @property
    def roi(self) -> float | None:
        return self.payout / self.stake if self.stake else None


def score_day(day: Day) -> Score:
    """◎ (the AI's top pick) at 100 yen win bets, against final results and final odds."""
    score = Score()
    for race in day.races:
        top = race.top
        if top is None:
            continue
        if race.stage == AFTER_POST:
            score.after_post += 1
            continue
        score.races += 1
        if not race.finished or top.result is None or top.result.rank is None:
            continue
        score.settled += 1
        score.stake += 100
        if top.result.rank == 1:
            score.win += 1
            score.payout += 100 * (top.result.odds or 0.0)
        if top.result.rank <= 3:
            score.top3 += 1
        winner = race.winner
        if winner and winner.ai_rank and winner.ai_rank <= 3:
            score.top3_box_hit += 1
    return score


@dataclass
class JockeyLine:
    name: str
    code: str
    rides: list[tuple[Race, Runner]] = field(default_factory=list)
    season_win: float | None = None
    season_grade: str | None = None

    @property
    def wins(self) -> int:
        return sum(1 for _, r in self.rides if r.result and r.result.rank == 1)

    @property
    def top3(self) -> int:
        return sum(1 for _, r in self.rides if r.result and r.result.rank and r.result.rank <= 3)

    @property
    def finished(self) -> int:
        return sum(1 for _, r in self.rides if r.result and r.result.rank)

    @property
    def ai_tops(self) -> int:
        return sum(1 for _, r in self.rides if r.ai_rank == 1)

    @property
    def expected_wins(self) -> float:
        return sum(r.prob or 0.0 for _, r in self.rides)


def jockeys_of(day: Day) -> list[JockeyLine]:
    lines: dict[str, JockeyLine] = {}
    for race in day.races:
        for runner in race.active_runners:
            key = runner.jockey_code or runner.jockey
            if not key:
                continue
            line = lines.setdefault(key, JockeyLine(runner.jockey or runner.jockey_code, runner.jockey_code))
            if runner.jockey and not line.name:
                line.name = runner.jockey
            line.rides.append((race, runner))
            if runner.package_row and line.season_win is None:
                jw = R.jockey_win_rate(runner.package_row)
                if jw is not None:
                    line.season_win = jw
    jockey_scale = R.Percentiles([l.season_win for l in lines.values() if l.season_win is not None])
    for line in lines.values():
        if line.season_win is not None:
            line.season_grade = R.grade_for(jockey_scale(line.season_win))
    return sorted(lines.values(), key=lambda l: (-l.wins, -l.top3, -l.expected_wins, l.name))
