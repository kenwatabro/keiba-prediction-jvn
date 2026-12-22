import json
import sys
import tempfile
import unittest
from datetime import date, datetime, timedelta
from pathlib import Path
from urllib.error import URLError


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "scripts" / "mini_raceday"))

from netkeiba_collector import (  # noqa: E402
    JST,
    Collector,
    RaceEntry,
    build_tasks,
    decode_body,
    is_result_complete,
    load_state,
    next_wake_at,
    parse_race_list,
    select_due_tasks,
)


RACE_LIST_PAGE = """
<p class="RaceList_DataTitle"><small>5回</small> 中山 <small>3日目</small></p>
<li class="RaceList_DataItem ">
<a href="../race/shutuba.html?race_id=202606050311&rf=race_list" class="">
<div class="Race_Num"><span>11R</span></div>
<div class="RaceList_ItemContent">
<div class="RaceList_ItemTitle"><span class="ItemTitle">常総S</span></div>
<div class="RaceData">
<span class="RaceList_Itemtime">15:30 </span>
<span class="RaceList_ItemLong Turf">芝1800m</span>
<span class="RaceList_Itemnumber">16頭 </span>
</div></div></a>
<a href="../race/movie.html?race_id=202606050311&rf=race_list" class="LinkIconRaceMovie"></a>
</li>
<li class="RaceList_DataItem ">
<a href="../race/result.html?race_id=202606050301&rf=race_list" class="">
<div class="RaceList_ItemTitle"><span class="ItemTitle">2歳未勝利</span></div>
<div class="RaceData">
<span class="RaceList_Itemtime">9:55 </span>
<span class="RaceList_ItemLong Dart">ダ1200m</span>
<span class="RaceList_Itemnumber">16頭 </span>
</div></a>
</li>
"""


def race(race_id: str, hh: int, mm: int) -> RaceEntry:
    return RaceEntry(race_id, int(race_id[-2:]), datetime(2026, 12, 12, hh, mm, tzinfo=JST), "", "", 16)


class ParseTests(unittest.TestCase):
    def test_parse_race_list_reads_shutuba_and_result_links_sorted_by_post_time(self):
        races = parse_race_list(RACE_LIST_PAGE, date(2026, 12, 12))
        self.assertEqual([entry.race_id for entry in races], ["202606050301", "202606050311"])
        self.assertEqual(races[0].post_time, datetime(2026, 12, 12, 9, 55, tzinfo=JST))
        self.assertEqual(races[1].title, "常総S")
        self.assertEqual(races[1].course, "芝1800m")
        self.assertEqual(races[1].runners, 16)

    def test_parse_race_list_returns_empty_for_non_race_day(self):
        self.assertEqual(parse_race_list("<div class='RaceList_Box'></div>", date(2026, 12, 14)), [])

    def test_decode_body_honours_utf8_and_euc_jp(self):
        text = "<meta charset=\"utf-8\">ダノン"
        self.assertEqual(decode_body(text.encode("utf-8"), "text/html; charset=UTF-8"), text)
        self.assertEqual(decode_body("ダノン".encode("euc-jp"), "text/html; charset=EUC-JP"), "ダノン")
        self.assertEqual(decode_body(text.encode("utf-8"), ""), text)


class ScheduleTests(unittest.TestCase):
    def setUp(self):
        self.races = [race("202606050301", 9, 55), race("202606050311", 15, 30)]
        self.tasks = build_tasks(self.races, shutuba_offsets=(-60, -10), odds_offsets=(-30, -5), odds_types=("1",), past_offsets=())
        self.state = load_state(Path("/nonexistent/state.json"), self.tasks)

    def task_ids(self, tasks):
        return [task.task_id for task in tasks]

    def test_nothing_due_before_first_offset(self):
        now = datetime(2026, 12, 12, 8, 50, tzinfo=JST)
        self.assertEqual(select_due_tasks(self.tasks, self.state, now), [])
        self.assertEqual(next_wake_at(self.tasks, self.state), datetime(2026, 12, 12, 8, 55, tzinfo=JST))

    def test_late_start_runs_only_latest_snapshot_and_marks_past_races_missed(self):
        now = datetime(2026, 12, 12, 15, 26, tzinfo=JST)
        due = select_due_tasks(self.tasks, self.state, now)
        self.assertEqual(
            self.task_ids(due),
            [
                "202606050301:result:+10",
                "202606050311:shutuba:-10",
                "202606050311:odds:t1:-5",
            ],
        )
        statuses = {task_id: value["status"] for task_id, value in self.state["tasks"].items()}
        self.assertEqual(statuses["202606050301:shutuba:-60"], "missed")
        self.assertEqual(statuses["202606050301:odds:t1:-5"], "missed")
        self.assertEqual(statuses["202606050311:shutuba:-60"], "superseded")
        self.assertEqual(statuses["202606050311:odds:t1:-30"], "superseded")


def result_page(rows, laps=True, jump=False):
    body = "".join('<tr  class="HorseList"><td>x</td></tr>' for _ in range(rows))
    head = f'<div class="RaceData01"><span>{"障3000m" if jump else "芝1600m"}</span></div>'
    lap = '<table class="RaceCommon_Table Race_HaronTime"></table>' if laps else ""
    return f'{head}<table id="All_Result_Table">{body}</table><table class="Payout_Detail_Table"></table>{lap}'.encode("utf-8")


def shutuba_page(runners, cancelled=0):
    rows = '<tr class="HorseList" id="tr_1"></tr>' * runners + '<tr class="HorseList Cancel" id="tr_9"></tr>' * cancelled
    return f'<table><tr class="HorseList" role="row"></tr>{rows}</table>'  # template row must not count


class FakeFetch:
    def __init__(self, responses):
        self.responses = list(responses)
        self.urls = []

    def __call__(self, url):
        self.urls.append(url)
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


class CollectorTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.day_dir = Path(self.tmp.name) / "20261212"
        self.race = race("202606050311", 15, 30)
        self.now = datetime(2026, 12, 12, 15, 40, tzinfo=JST)

    def tearDown(self):
        self.tmp.cleanup()

    def result_task(self):
        tasks = build_tasks([self.race], shutuba_offsets=(), odds_offsets=(), odds_types=(), past_offsets=())
        state = load_state(self.day_dir / "state.json", tasks)
        return tasks[0], state["tasks"][tasks[0].task_id]

    def test_unconfirmed_result_is_discarded_and_retried(self):
        task, task_state = self.result_task()
        fetch = FakeFetch([(b"<html>no payout</html>", "text/html; charset=utf-8")])
        Collector(self.day_dir, fetch, now_fn=lambda: self.now).run_task(task, task_state)
        self.assertEqual(task_state["status"], "retrying")
        self.assertEqual(task_state["next_attempt_at"], (self.now + timedelta(minutes=10)).isoformat())
        self.assertEqual(list((self.day_dir / "202606050311").glob("result_*.html")), [])

    def test_final_result_saves_page_and_final_odds_with_log(self):
        task, task_state = self.result_task()
        fetch = FakeFetch(
            [
                (result_page(16), "text/html; charset=utf-8"),
                (b'{"status":"result"}', "application/json"),
            ]
        )
        Collector(self.day_dir, fetch, now_fn=lambda: self.now).run_task(task, task_state)
        self.assertEqual(task_state["status"], "done")
        self.assertEqual(
            task_state["paths"],
            ["202606050311/result_p010_154000.html", "202606050311/odds_t1_final_154000.json"],
        )
        log = [json.loads(line) for line in (self.day_dir / "fetch_log.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertEqual([entry["kind"] for entry in log], ["result", "odds_final"])
        self.assertEqual(log[0]["minutes_to_post"], -10.0)

    def test_result_gives_up_after_limit(self):
        task, task_state = self.result_task()
        late = self.race.post_time + timedelta(minutes=175)
        fetch = FakeFetch([URLError("down")])
        Collector(self.day_dir, fetch, now_fn=lambda: late).run_task(task, task_state)
        self.assertEqual(task_state["status"], "failed")

    def test_pre_race_fetch_error_backs_off(self):
        tasks = build_tasks([self.race], shutuba_offsets=(-10,), odds_offsets=(), odds_types=(), past_offsets=())
        state = load_state(self.day_dir / "state.json", tasks)
        task = tasks[0]
        now = datetime(2026, 12, 12, 15, 21, tzinfo=JST)
        Collector(self.day_dir, FakeFetch([URLError("down")]), now_fn=lambda: now).run_task(task, state["tasks"][task.task_id])
        self.assertEqual(state["tasks"][task.task_id]["status"], "pending")
        self.assertEqual(select_due_tasks(tasks, state, now + timedelta(seconds=30)), [])
        self.assertEqual(select_due_tasks(tasks, state, now + timedelta(seconds=61)), [task])


    def test_past_page_is_fetched_once_early(self):
        tasks = build_tasks([self.race], shutuba_offsets=(), odds_offsets=(), odds_types=(), past_offsets=(-720,))
        past = [task for task in tasks if task.kind == "past"]
        self.assertEqual(len(past), 1)
        state = load_state(self.day_dir / "state.json", tasks)
        morning = datetime(2026, 12, 12, 8, 30, tzinfo=JST)
        self.assertEqual(select_due_tasks(tasks, state, morning), past)
        fetch = FakeFetch([(b"<html>past</html>", "text/html; charset=UTF-8")])
        Collector(self.day_dir, fetch, now_fn=lambda: morning).run_task(past[0], state["tasks"][past[0].task_id])
        self.assertIn("shutuba_past.html?race_id=202606050311", fetch.urls[0])
        self.assertEqual(state["tasks"][past[0].task_id]["paths"], ["202606050311/past_m720_083000.html"])


if __name__ == "__main__":
    unittest.main()


class ResultCompletenessTests(unittest.TestCase):
    setUp = CollectorTests.setUp
    tearDown = CollectorTests.tearDown
    result_task = CollectorTests.result_task
    def test_provisional_top_five_is_kept_and_retried(self):
        race_dir = self.day_dir / "202606050311"
        race_dir.mkdir(parents=True)
        (race_dir / "shutuba_m010_152000.html").write_text(shutuba_page(12, cancelled=1), encoding="utf-8")
        task, task_state = self.result_task()
        fetch = FakeFetch([(result_page(5), "text/html; charset=utf-8")])
        Collector(self.day_dir, fetch, now_fn=lambda: self.now).run_task(task, task_state)
        self.assertEqual(task_state["status"], "retrying")
        self.assertIn("incomplete (5 rows)", task_state["last_error"])
        self.assertEqual(len(list(race_dir.glob("result_*.html"))), 1)

        later = self.now + timedelta(minutes=10)
        fetch = FakeFetch([(result_page(12), "text/html; charset=utf-8"), (b"{}", "application/json")])
        Collector(self.day_dir, fetch, now_fn=lambda: later).run_task(task, task_state)
        self.assertEqual(task_state["status"], "done")
        self.assertEqual(len(list(race_dir.glob("result_*.html"))), 2)

    def test_incomplete_result_at_give_up_still_finishes(self):
        task, task_state = self.result_task()
        late = task.post_time + timedelta(minutes=175)
        fetch = FakeFetch([(result_page(5), "text/html; charset=utf-8"), (b"{}", "application/json")])
        Collector(self.day_dir, fetch, now_fn=lambda: late).run_task(task, task_state)
        self.assertEqual(task_state["status"], "done")
        self.assertIn("give-up", task_state["last_error"])


class LapTableTests(unittest.TestCase):
    def test_full_table_without_laps_is_not_complete_yet(self):
        self.assertFalse(is_result_complete(result_page(16, laps=False).decode(), 16))
        self.assertTrue(is_result_complete(result_page(16).decode(), 16))

    def test_jump_race_needs_no_laps(self):
        self.assertTrue(is_result_complete(result_page(12, laps=False, jump=True).decode(), 12))

