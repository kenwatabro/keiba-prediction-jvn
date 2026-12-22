import math
import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from dashboard import data as D  # noqa: E402
from netkeiba.result import ResultRow  # noqa: E402
from review import weekly as W  # noqa: E402


def runner(umaban, prob, rank, odds, ninki, ai_rank, result=True):
    r = D.Runner(umaban=umaban, waku=1, name=f"H{umaban}", horse_id="", sex_age="", futan=None, jockey="", jockey_code="", trainer_code="")
    r.prob, r.ai_rank, r.odds = prob, ai_rank, odds
    if result:
        r.result = ResultRow(rank, str(rank), 1, umaban, "", f"H{umaban}", "", "", "", ninki, odds, None, [], None, None)
    return r


def race(runners, key="2026121306050401"):
    return D.Race(race_key=key, race_id="202606050401", venue="中山", race_num=1, post_time="10:00", name="テスト",
                  grade="", surface="芝", distance=1600, course_note="", baba="", runners=runners, stage="直前", finished=True)


class SettleTests(unittest.TestCase):
    def test_partial_result_is_not_settled(self):
        # netkeiba's provisional page lists only the first five: the race must not count.
        rs = [runner(1, 0.5, 1, 2.0, 1, 1), runner(2, 0.3, None, 4.0, 2, 2, result=False), runner(3, 0.2, 2, 6.0, 3, 3)]
        self.assertIsNone(W.settle(race(rs)))

    def test_tally_scores_top_pick_and_log_loss(self):
        rs = [runner(1, 0.5, 2, 2.0, 1, 1), runner(2, 0.3, 1, 4.0, 2, 2), runner(3, 0.2, 3, 4.0, 3, 3)]
        s = W.settle(race(rs))
        t = W.Tally()
        t.add(s)
        d = t.as_dict()
        self.assertEqual((d["races"], d["win"], d["top3"]), (1, 0, 1))
        self.assertEqual(d["roi"], 0.0)
        self.assertAlmostEqual(d["model_logloss"], -math.log(0.3))
        self.assertAlmostEqual(d["market_logloss"], -math.log(0.25 / 1.0))

    def test_market_saw_model_missed(self):
        rs = [runner(1, 0.4, 5, 2.0, 1, 1)] + [runner(i, 0.1, i, 20.0, i, i) for i in range(2, 6)] + [runner(6, 0.05, 1, 5.0, 2, 6)]
        m = W.misses([W.settle(race(rs))])
        self.assertEqual(len(m["market_saw_model_missed"]), 1)
        self.assertEqual(m["market_saw_model_missed"][0]["winner"]["umaban"], 6)

    def test_markdown_renders_without_days(self):
        review = W.WeeklyReview(end=D.date(2026, 12, 13), days=[])
        self.assertIn("レースデータがありません", W.to_markdown(review))


if __name__ == "__main__":
    unittest.main()


class AfterPostTests(unittest.TestCase):
    def rows(self, fetched):
        return [{"RaceDate": "2026-12-20", "HassoTime": "1330", "LiveOddsFetchedAt": fetched}]

    def test_prediction_after_post_time_is_flagged(self):
        self.assertTrue(D.made_after_post(self.rows("2026-12-20T14:12:42+09:00")))
        self.assertFalse(D.made_after_post(self.rows("2026-12-20T13:10:00+09:00")))

    def test_monitor_time_is_used_when_rows_have_no_timestamp(self):
        from datetime import datetime
        rows = self.rows("")
        self.assertTrue(D.made_after_post(rows, datetime(2026, 12, 20, 14, 0)))
        self.assertFalse(D.made_after_post(rows, None))

    def test_after_post_race_is_excluded_with_reason(self):
        rs = [runner(1, 0.5, 1, 2.0, 1, 1), runner(2, 0.5, 2, 2.0, 2, 2)]
        r = race(rs)
        r.stage = D.AFTER_POST
        self.assertIsNone(W.settle(r))
        self.assertEqual(W.exclusion_reason(r), "発走後に作った予想")

    def test_prediction_time_market_log_loss(self):
        rs = [runner(1, 0.6, 1, 2.0, 1, 1), runner(2, 0.4, 2, 2.0, 2, 2)]
        rs[0].pred_odds, rs[1].pred_odds = 4.0, (4.0 / 3)  # market then: 25% / 75%
        t = W.Tally()
        t.add(W.settle(race(rs)))
        d = t.as_dict()
        self.assertAlmostEqual(d["pred_market_logloss"], -math.log(0.25), places=6)
        self.assertAlmostEqual(d["pred_model_logloss"], -math.log(0.6), places=6)

    def test_value_bets_use_prediction_time_odds(self):
        rs = [runner(1, 0.5, 1, 3.0, 1, 1), runner(2, 0.3, 2, 6.0, 2, 2), runner(3, 0.2, 3, 9.0, 3, 3)]
        # Final odds make all three look like value; at prediction time only horse 1 was.
        rs[0].pred_odds, rs[1].pred_odds, rs[2].pred_odds = 3.0, 3.0, 4.0
        v = W.value_bets([W.settle(race(rs))])
        self.assertEqual((v["bets"], v["hits"]), (1, 1))
        self.assertAlmostEqual(v["roi"], 3.0)

