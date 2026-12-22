"""Archive netkeiba race-day pages for every JRA race, independent of the weekend package.

The collector stores raw responses with fetch timestamps so that same-day-only
information (body weight bulletins, scratches, jockey changes, track condition,
odds movement) is kept even on weeks when no JRA-VAN fetch or package build ran.
Parsing into model features is intentionally left to later batch jobs.

Layout under --output-root:

    YYYYMMDD/
        race_list_HHMMSS.html
        fetch_log.jsonl
        state.json
        <race_id>/
            shutuba_m060_HHMMSS.html
            odds_t1_m030_HHMMSS.json
            result_p010_HHMMSS.html
            odds_t1_final_HHMMSS.json
"""

import argparse
import json
import os
import re
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Callable, Iterator
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


PROJECT_ROOT = Path(__file__).resolve().parents[2]
JST = timezone(timedelta(hours=9))
USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
)
RACE_LIST_URL = "https://race.netkeiba.com/top/race_list_sub.html?kaisai_date={date}"
SHUTUBA_URL = "https://race.netkeiba.com/race/shutuba.html?race_id={race_id}"
PAST_URL = "https://race.netkeiba.com/race/shutuba_past.html?race_id={race_id}"
RESULT_URL = "https://race.netkeiba.com/race/result.html?race_id={race_id}"
ODDS_URL = "https://race.netkeiba.com/api/api_get_jra_odds.html?race_id={race_id}&type={odds_type}&action=init"

DEFAULT_SHUTUBA_OFFSETS = (-60, -30, -10)
DEFAULT_ODDS_OFFSETS = (-60, -30, -15, -5, -2)
# The past-five-runs page only changes with scratches or jockey changes, so one early copy
# (fetched as soon as the collector starts in the morning) feeds the dashboard's pace view.
DEFAULT_PAST_OFFSETS = (-720,)
DEFAULT_ODDS_TYPES = ("1",)
RESULT_FIRST_OFFSET = 10
RESULT_RETRY_MINUTES = 10
RESULT_GIVE_UP_OFFSET = 180
PRE_RACE_RETRY_SECONDS = 60
TERMINAL_STATUSES = {"done", "missed", "superseded", "failed"}


@dataclass(frozen=True)
class RaceEntry:
    race_id: str
    race_num: int
    post_time: datetime
    title: str
    course: str
    runners: int | None


@dataclass(frozen=True)
class Task:
    race_id: str
    kind: str  # "shutuba", "past", "odds", "result"
    offset_minutes: int
    due_at: datetime
    post_time: datetime
    odds_type: str = ""

    @property
    def task_id(self) -> str:
        suffix = f":t{self.odds_type}" if self.odds_type else ""
        return f"{self.race_id}:{self.kind}{suffix}:{self.offset_minutes:+d}"

    @property
    def series(self) -> str:
        return f"{self.race_id}:{self.kind}:{self.odds_type}"


def jst_now() -> datetime:
    return datetime.now(JST)


def offset_label(offset_minutes: int) -> str:
    prefix = "m" if offset_minutes < 0 else "p"
    return f"{prefix}{abs(offset_minutes):03d}"


def strip_tags(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", text)).strip()


def decode_body(raw: bytes, content_type: str = "") -> str:
    """Decode netkeiba responses. Pages moved from EUC-JP to UTF-8, so honour the declared charset."""
    match = re.search(r"charset=([\w-]+)", content_type or "", flags=re.IGNORECASE)
    if not match:
        match = re.search(rb'<meta[^>]+charset="?([\w-]+)', raw[:2048], flags=re.IGNORECASE)
    charset = match.group(1) if match else "utf-8"
    if isinstance(charset, bytes):
        charset = charset.decode("ascii", errors="ignore")
    try:
        return raw.decode(charset)
    except (LookupError, UnicodeDecodeError):
        return raw.decode("utf-8", errors="replace")


def parse_race_list(page: str, race_date: date) -> list[RaceEntry]:
    entries: dict[str, RaceEntry] = {}
    blocks = re.split(r'<li class="RaceList_DataItem', page)[1:]
    for block in blocks:
        id_match = re.search(r"race_id=(\d{12})", block)
        time_match = re.search(r'<span class="RaceList_Itemtime">\s*(\d{1,2}):(\d{2})', block)
        if not id_match or not time_match:
            continue
        race_id = id_match.group(1)
        title_match = re.search(r'<span class="ItemTitle">(.*?)</span>', block, flags=re.DOTALL)
        course_match = re.search(r'<span class="RaceList_ItemLong[^"]*">(.*?)</span>', block, flags=re.DOTALL)
        runners_match = re.search(r'<span class="RaceList_Itemnumber">\s*(\d+)', block)
        post_time = datetime(
            race_date.year,
            race_date.month,
            race_date.day,
            int(time_match.group(1)),
            int(time_match.group(2)),
            tzinfo=JST,
        )
        entries[race_id] = RaceEntry(
            race_id=race_id,
            race_num=int(race_id[-2:]),
            post_time=post_time,
            title=strip_tags(title_match.group(1)) if title_match else "",
            course=strip_tags(course_match.group(1)) if course_match else "",
            runners=int(runners_match.group(1)) if runners_match else None,
        )
    return sorted(entries.values(), key=lambda entry: (entry.post_time, entry.race_id))


def build_tasks(
    races: list[RaceEntry],
    shutuba_offsets: tuple[int, ...] = DEFAULT_SHUTUBA_OFFSETS,
    odds_offsets: tuple[int, ...] = DEFAULT_ODDS_OFFSETS,
    odds_types: tuple[str, ...] = DEFAULT_ODDS_TYPES,
    past_offsets: tuple[int, ...] = DEFAULT_PAST_OFFSETS,
) -> list[Task]:
    tasks: list[Task] = []
    for race in races:
        for offset in past_offsets:
            tasks.append(Task(race.race_id, "past", offset, race.post_time + timedelta(minutes=offset), race.post_time))
        for offset in shutuba_offsets:
            tasks.append(Task(race.race_id, "shutuba", offset, race.post_time + timedelta(minutes=offset), race.post_time))
        for odds_type in odds_types:
            for offset in odds_offsets:
                tasks.append(
                    Task(race.race_id, "odds", offset, race.post_time + timedelta(minutes=offset), race.post_time, odds_type)
                )
        tasks.append(
            Task(
                race.race_id,
                "result",
                RESULT_FIRST_OFFSET,
                race.post_time + timedelta(minutes=RESULT_FIRST_OFFSET),
                race.post_time,
            )
        )
    return sorted(tasks, key=lambda task: (task.due_at, task.race_id, task.kind))


def default_task_state(task: Task) -> dict[str, object]:
    return {"status": "pending", "due_at": task.due_at.isoformat(), "attempts": 0, "paths": [], "last_error": None}


def load_state(state_path: Path, tasks: list[Task]) -> dict[str, object]:
    state: dict[str, object] = {"tasks": {}}
    if state_path.exists():
        state = json.loads(state_path.read_text(encoding="utf-8"))
    task_states = state.setdefault("tasks", {})
    for task in tasks:
        task_states.setdefault(task.task_id, default_task_state(task))
    return state


def save_state(state_path: Path, state: dict[str, object]) -> None:
    state_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = state_path.with_suffix(".tmp")
    tmp_path.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp_path.replace(state_path)


def select_due_tasks(tasks: list[Task], state: dict[str, object], now: datetime) -> list[Task]:
    """Return tasks to run now, marking stale pre-race snapshots as missed or superseded.

    A pre-race snapshot is only meaningful before post time. When several snapshots of the
    same series are overdue at once (for example after a late start), only the latest runs.
    """
    task_states = state["tasks"]
    due: list[Task] = []
    latest_due_by_series: dict[str, Task] = {}
    for task in tasks:
        task_state = task_states[task.task_id]
        if task_state["status"] in TERMINAL_STATUSES:
            continue
        if task.kind == "result":
            next_try = task_state.get("next_attempt_at")
            next_try_at = datetime.fromisoformat(next_try) if next_try else task.due_at
            if now >= next_try_at:
                due.append(task)
            continue
        if now >= task.post_time:
            task_state["status"] = "missed"
            continue
        if now < task.due_at:
            continue
        next_try = task_state.get("next_attempt_at")
        if next_try and now < datetime.fromisoformat(next_try):
            continue
        previous = latest_due_by_series.get(task.series)
        if previous is None or task.due_at > previous.due_at:
            if previous is not None:
                task_states[previous.task_id]["status"] = "superseded"
            latest_due_by_series[task.series] = task
        else:
            task_state["status"] = "superseded"
    due.extend(latest_due_by_series.values())
    return sorted(due, key=lambda task: (task.due_at, task.race_id, task.kind))


def next_wake_at(tasks: list[Task], state: dict[str, object]) -> datetime | None:
    candidates: list[datetime] = []
    for task in tasks:
        task_state = state["tasks"][task.task_id]
        if task_state["status"] in TERMINAL_STATUSES:
            continue
        next_try = task_state.get("next_attempt_at")
        candidates.append(datetime.fromisoformat(next_try) if next_try else task.due_at)
    return min(candidates) if candidates else None


def is_result_final(page: str) -> bool:
    """Payouts are posted: the order of the first finishers is official."""
    return "Payout_Detail_Table" in page


RESULT_ROW_RE = re.compile(r'<tr\s+class="[^"]*HorseList')
# Horse rows carry id="tr_<umaban>"; the page also has template rows with class HorseList.
SHUTUBA_ROW_RE = re.compile(r'<tr\s+class="(HorseList[^"]*)"\s+id="tr_\d+"')


def result_row_count(page: str) -> int:
    return len(RESULT_ROW_RE.findall(page))


def expected_runners(race_dir: Path) -> int | None:
    """Runners still in the race, from the newest entry page; None when no entry page was saved."""
    pages = sorted(race_dir.glob("shutuba_*.html"), key=lambda p: p.stat().st_mtime)
    if not pages:
        return None
    classes = SHUTUBA_ROW_RE.findall(pages[-1].read_text(encoding="utf-8", errors="replace"))
    return sum(1 for c in classes if "Cancel" not in c) or None


def is_result_complete(page: str, expected: int | None) -> bool:
    """The full finishing table is in, not just the provisional first five that netkeiba shows
    right after the race (those pages already carry payouts)."""
    if not is_result_final(page):
        return False
    rows = result_row_count(page)
    if not (rows >= expected if expected else rows > 5):
        return False
    # The lap table comes a few minutes after the payouts. Jump races have none.
    return "Race_HaronTime" in page or is_jump_race(page)


def is_jump_race(page: str) -> bool:
    data01 = re.search(r'<div class="RaceData01">(.*?)</div>', page, flags=re.DOTALL)
    return bool(data01 and re.search(r"障\s*\d", re.sub(r"<[^>]+>", " ", data01.group(1))))


class Fetcher:
    def __init__(self, min_interval_seconds: float, timeout_seconds: float = 20.0) -> None:
        self.min_interval_seconds = min_interval_seconds
        self.timeout_seconds = timeout_seconds
        self._last_request_at = 0.0

    def get(self, url: str) -> tuple[bytes, str]:
        wait = self.min_interval_seconds - (time.monotonic() - self._last_request_at)
        if wait > 0:
            time.sleep(wait)
        request = Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with urlopen(request, timeout=self.timeout_seconds) as response:
                return response.read(), response.headers.get("Content-Type", "")
        finally:
            self._last_request_at = time.monotonic()


class Collector:
    def __init__(self, day_dir: Path, fetch: Callable[[str], tuple[bytes, str]], now_fn: Callable[[], datetime] = jst_now) -> None:
        self.day_dir = day_dir
        self.fetch = fetch
        self.now_fn = now_fn
        self.log_path = day_dir / "fetch_log.jsonl"

    def _log(self, record: dict[str, object]) -> None:
        self.day_dir.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    def fetch_and_save(self, url: str, path: Path, race_id: str, kind: str, task: Task | None = None) -> tuple[Path, str]:
        fetched_at = self.now_fn()
        record: dict[str, object] = {
            "fetched_at": fetched_at.isoformat(),
            "race_id": race_id,
            "kind": kind,
            "url": url,
        }
        if task is not None:
            record["task_id"] = task.task_id
            record["minutes_to_post"] = round((task.post_time - fetched_at).total_seconds() / 60, 1)
        try:
            raw, content_type = self.fetch(url)
        except (HTTPError, URLError, TimeoutError, OSError) as exc:
            record["error"] = f"{type(exc).__name__}: {exc}"
            self._log(record)
            raise
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
        record.update({"path": str(path.relative_to(self.day_dir)), "bytes": len(raw), "content_type": content_type})
        self._log(record)
        return path, decode_body(raw, content_type)

    def run_task(self, task: Task, task_state: dict[str, object]) -> None:
        now = self.now_fn()
        stamp = now.strftime("%H%M%S")
        race_dir = self.day_dir / task.race_id
        task_state["attempts"] = int(task_state.get("attempts", 0)) + 1
        task_state["last_attempt_at"] = now.isoformat()
        task_state["last_error"] = None
        try:
            if task.kind in ("shutuba", "past"):
                url = (SHUTUBA_URL if task.kind == "shutuba" else PAST_URL).format(race_id=task.race_id)
                name = f"{task.kind}_{offset_label(task.offset_minutes)}_{stamp}.html"
                path, _ = self.fetch_and_save(url, race_dir / name, task.race_id, task.kind, task)
                task_state["paths"].append(str(path.relative_to(self.day_dir)))
                task_state["status"] = "done"
            elif task.kind == "odds":
                url = ODDS_URL.format(race_id=task.race_id, odds_type=task.odds_type)
                name = f"odds_t{task.odds_type}_{offset_label(task.offset_minutes)}_{stamp}.json"
                path, _ = self.fetch_and_save(url, race_dir / name, task.race_id, task.kind, task)
                task_state["paths"].append(str(path.relative_to(self.day_dir)))
                task_state["status"] = "done"
            elif task.kind == "result":
                self._run_result_task(task, task_state, race_dir, now, stamp)
            else:
                raise ValueError(f"Unknown task kind: {task.kind}")
        except (HTTPError, URLError, TimeoutError, OSError) as exc:
            task_state["last_error"] = f"{type(exc).__name__}: {exc}"
            if task.kind == "result":
                self._schedule_result_retry(task, task_state, now)
            else:
                # Pre-race snapshots stay pending and are retried until post time.
                task_state["next_attempt_at"] = (now + timedelta(seconds=PRE_RACE_RETRY_SECONDS)).isoformat()

    def _run_result_task(self, task: Task, task_state: dict[str, object], race_dir: Path, now: datetime, stamp: str) -> None:
        url = RESULT_URL.format(race_id=task.race_id)
        path, page = self.fetch_and_save(url, race_dir / f"result_{offset_label(task.offset_minutes)}_{stamp}.html", task.race_id, "result", task)
        if not is_result_final(page):
            path.unlink(missing_ok=True)
            task_state["last_error"] = "result not final yet"
            self._schedule_result_retry(task, task_state, now)
            return
        task_state["paths"].append(str(path.relative_to(self.day_dir)))
        if not is_result_complete(page, expected_runners(race_dir)):
            # Keep the provisional page (the winner is already official) and come back for the full table.
            task_state["last_error"] = f"result incomplete ({result_row_count(page)} rows)"
            self._schedule_result_retry(task, task_state, now)
            if task_state["status"] == "retrying":
                return
            task_state["last_error"] = f"result still incomplete at give-up ({result_row_count(page)} rows)"
        odds_url = ODDS_URL.format(race_id=task.race_id, odds_type="1")
        odds_path, _ = self.fetch_and_save(odds_url, race_dir / f"odds_t1_final_{stamp}.json", task.race_id, "odds_final", task)
        task_state["paths"].append(str(odds_path.relative_to(self.day_dir)))
        task_state["status"] = "done"
        task_state.pop("next_attempt_at", None)

    @staticmethod
    def _schedule_result_retry(task: Task, task_state: dict[str, object], now: datetime) -> None:
        next_try = now + timedelta(minutes=RESULT_RETRY_MINUTES)
        if next_try > task.post_time + timedelta(minutes=RESULT_GIVE_UP_OFFSET):
            task_state["status"] = "failed"
            task_state.pop("next_attempt_at", None)
            return
        task_state["status"] = "retrying"
        task_state["next_attempt_at"] = next_try.isoformat()


@contextmanager
def process_lock(lock_path: Path) -> Iterator[bool]:
    import fcntl

    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("w", encoding="utf-8") as handle:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
            return
        handle.write(f"{os.getpid()}\n")
        handle.flush()
        try:
            yield True
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def load_race_list(collector: Collector, race_date: date, attempts: int, retry_seconds: float) -> list[RaceEntry]:
    date_text = race_date.strftime("%Y%m%d")
    url = RACE_LIST_URL.format(date=date_text)
    last_error: Exception | None = None
    for attempt in range(1, attempts + 1):
        stamp = collector.now_fn().strftime("%H%M%S")
        try:
            _, page = collector.fetch_and_save(url, collector.day_dir / f"race_list_{stamp}.html", "", "race_list")
            return parse_race_list(page, race_date)
        except (HTTPError, URLError, TimeoutError, OSError) as exc:
            last_error = exc
            print(f"Race list fetch failed ({attempt}/{attempts}): {exc}")
            if attempt < attempts:
                time.sleep(retry_seconds)
    raise RuntimeError(f"Could not fetch race list for {date_text}: {last_error}")


def summarize(tasks: list[Task], state: dict[str, object]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for task in tasks:
        status = str(state["tasks"][task.task_id]["status"])
        counts[status] = counts.get(status, 0) + 1
    return counts


def run(args: argparse.Namespace) -> int:
    race_date = datetime.strptime(args.date.replace("-", ""), "%Y%m%d").date()
    output_root = Path(args.output_root)
    day_dir = output_root / race_date.strftime("%Y%m%d")
    lock_path = Path(args.lock_file) if args.lock_file else output_root / "netkeiba_collector.lock"

    with process_lock(lock_path) as acquired:
        if not acquired:
            print(f"Another netkeiba collector is already active: {lock_path}")
            return 0

        fetcher = Fetcher(min_interval_seconds=args.min_interval_seconds)
        collector = Collector(day_dir, fetcher.get)
        races = load_race_list(collector, race_date, attempts=args.race_list_attempts, retry_seconds=args.race_list_retry_seconds)
        if not races:
            print(f"No JRA races listed on netkeiba for {race_date.isoformat()}.")
            return 0
        for race in races:
            print(f"{race.post_time:%H:%M} {race.race_id} {race.title} {race.course} runners={race.runners}")

        tasks = build_tasks(
            races,
            shutuba_offsets=tuple(args.shutuba_offsets),
            odds_offsets=tuple(args.odds_offsets),
            odds_types=tuple(args.odds_types),
            past_offsets=tuple(args.past_offsets),
        )
        state_path = day_dir / "state.json"
        state = load_state(state_path, tasks)
        state["races"] = {
            race.race_id: {"post_time": race.post_time.isoformat(), "title": race.title, "course": race.course, "runners": race.runners}
            for race in races
        }
        save_state(state_path, state)

        while True:
            now = jst_now()
            for task in select_due_tasks(tasks, state, now):
                collector.run_task(task, state["tasks"][task.task_id])
                save_state(state_path, state)
            save_state(state_path, state)
            wake_at = next_wake_at(tasks, state)
            if args.once or wake_at is None:
                break
            sleep_seconds = (wake_at - jst_now()).total_seconds()
            # Pending snapshots that failed are retried on a short cadence until post time.
            sleep_seconds = min(max(sleep_seconds, 1.0), args.max_sleep_seconds)
            time.sleep(sleep_seconds)

    print(f"Collector finished for {race_date.isoformat()}: {summarize(tasks, state)}")
    return 0


def parse_int_list(text: str) -> list[int]:
    return [int(value) for value in text.split(",") if value.strip()]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Archive netkeiba race-day pages for every JRA race on a date.")
    parser.add_argument("--date", default=jst_now().date().isoformat(), help="Race date as YYYY-MM-DD or YYYYMMDD. Defaults to today in JST.")
    parser.add_argument(
        "--output-root",
        default=os.environ.get("NETKEIBA_ARCHIVE_ROOT", str(PROJECT_ROOT / "data" / "netkeiba_archive")),
        help="Archive root. Defaults to NETKEIBA_ARCHIVE_ROOT or data/netkeiba_archive.",
    )
    parser.add_argument("--lock-file", default=None)
    parser.add_argument("--shutuba-offsets", type=parse_int_list, default=list(DEFAULT_SHUTUBA_OFFSETS), help="Minutes relative to post time, comma separated.")
    parser.add_argument("--odds-offsets", type=parse_int_list, default=list(DEFAULT_ODDS_OFFSETS), help="Minutes relative to post time, comma separated.")
    parser.add_argument("--past-offsets", type=parse_int_list, default=list(DEFAULT_PAST_OFFSETS), help="Minutes relative to post time for shutuba_past.html, comma separated; empty to skip.")
    parser.add_argument(
        "--odds-types",
        type=lambda text: [value.strip() for value in text.split(",") if value.strip()],
        default=list(DEFAULT_ODDS_TYPES),
        help="netkeiba odds API types, comma separated. 1=win/place, 4=umaren, 5=wide.",
    )
    parser.add_argument("--min-interval-seconds", type=float, default=3.0, help="Minimum gap between HTTP requests.")
    parser.add_argument("--max-sleep-seconds", type=float, default=300.0)
    parser.add_argument("--race-list-attempts", type=int, default=6)
    parser.add_argument("--race-list-retry-seconds", type=float, default=120.0)
    parser.add_argument("--once", action="store_true", help="Run one pass of due tasks and exit.")
    return parser.parse_args(argv)


def main() -> None:
    raise SystemExit(run(parse_args()))


if __name__ == "__main__":
    main()
