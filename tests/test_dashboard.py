import json
import sys
import tempfile
import unittest
from datetime import date
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts" / "mini_raceday"))

from dashboard import pace as P  # noqa: E402
from dashboard import ranks as R  # noqa: E402
from netkeiba.past import parse_shutuba_past  # noqa: E402
from netkeiba.result import is_final, parse_result, parse_win_odds  # noqa: E402

PAST_ROW = """
<tr  class="HorseList" id="tr_15">
<td class="Waku1">1</td> <td class="Waku">1</td>
<td class="Horse_Info"><div class="fc">
 <div class="Horse01 fc">ホッコータルマエ</div>
 <div class="Horse02"><a href="https://db.netkeiba.com/horse/2024102856" target="_blank"> ローブリッター</a></div>
 <div class="Horse03">ローブドヴルール</div><div class="Horse04">(サウスヴィグラス)</div>
 <div class="Horse06 fc"><img src="x.png" alt=""><span class="kyakusitu">差</span>中1週</div>
</div></td>
<td class="Jockey"><span class="Barei">牝2黒鹿</span><a href="https://db.netkeiba.com/jockey/result/recent/00689" target="_blank">江田照</a><br /><span>55.0</span></td>
<td class="Past" id="myhorse_202605050901"><div class="Data_Item">
 <div class="Data01"><span>2026.11.30&nbsp;東京</span><span class="Num">8</span></div>
 <div class="Data02"><a href="https://db.netkeiba.com/race/202605050901">2歳未勝利 </a></div>
 <div class="Data05">ダ1400 1:28.2 <strong>良</strong></div>
 <div class="Data03">16頭&nbsp;9番&nbsp;10人 江田照男 55.0</div>
 <div class="Data06">7-8&nbsp;(38.9)&nbsp;464(-10)</div>
</div></td>
<td class="Past"><div class="Data_Item">
 <div class="Data01"><span>2026.10.11&nbsp;東京</span><span class="Num">中止</span></div>
 <div class="Data05">芝1600 &nbsp;<strong>稍</strong></div>
 <div class="Data03">15頭&nbsp;3番&nbsp;11人 江田照男 55.0</div>
 <div class="Data06">&nbsp;(0.0)&nbsp;</div>
</div></td>
</tr>
"""

RESULT_PAGE = """
<table id="All_Result_Table"><tbody>
<tr  class="FirstDisplay HorseList" class="HorseList">
<td class="Result_Num"><div class="Rank">1</div></td><td class="Num Waku8"><div>8</div></td><td class="Num Txt_C"><div>17</div></td>
<td class="Horse_Info"><a href="https://db.netkeiba.com/horse/2021105143" title="ダノンデサイル"><span class="HorseNameSpan">ダノンデサイル</span></a></td>
<td class="Horse_Info Txt_C">牡5</td><td class="Jockey_Info">58.0</td><td class="Jockey"><span class="JockeyNameSpan"> 戸崎圭 </span></td>
<td class="Time"><span class="RaceTime">1:56.7</span></td><td class="Time"><span class="RaceTime"></span></td>
<td class="Odds Txt_C"><span class="OddsPeople">4</span></td><td class="Odds Txt_R"><span >10.8</span></td>
<td class="Time BgYellow"> 32.9 </td><td class="PassageRate"> 14-16-16 </td><td class="Trainer">安田</td><td class="Weight"> 516<small>(-4)</small></td>
</tr>
<tr class="HorseList">
<td class="Result_Num"><div class="Rank">取消</div></td><td class="Num Waku2"><div>3</div></td><td class="Num Txt_C"><div>3</div></td>
<td class="Horse_Info"><a href="https://db.netkeiba.com/horse/2022100001">トリケシ</a></td>
<td>牡4</td><td>57.0</td><td>騎手</td><td></td><td></td><td></td><td></td><td></td><td></td><td>厩舎</td><td></td>
</tr>
</tbody></table><table class="Payout_Detail_Table"></table>
"""


class ParserTests(unittest.TestCase):
    def test_past_page(self):
        horses = parse_shutuba_past(PAST_ROW)
        self.assertEqual(len(horses), 1)
        horse = horses[0]
        self.assertEqual((horse.umaban, horse.waku, horse.horse_id, horse.name), (1, 1, "2024102856", "ローブリッター"))
        self.assertEqual((horse.sire, horse.dam, horse.damsire), ("ホッコータルマエ", "ローブドヴルール", "サウスヴィグラス"))
        self.assertEqual((horse.style_label, horse.interval, horse.jockey), ("差", "中1週", "江田照"))
        run = horse.runs[0]
        self.assertEqual((run.date, run.venue, run.finish, run.surface, run.distance), ("2026-11-30", "東京", 8, "ダ", 1400))
        self.assertEqual((run.field_size, run.umaban, run.ninki, run.passing, run.last3f), (16, 9, 10, [7, 8], 38.9))
        self.assertEqual((run.body_weight, run.weight_diff), (464, -10))
        self.assertAlmostEqual(run.first_corner_pct, 6 / 15)
        stopped = horse.runs[1]
        self.assertIsNone(stopped.finish)
        self.assertEqual(stopped.passing, [])
        self.assertIsNone(stopped.first_corner_pct)

    def test_result_page(self):
        self.assertTrue(is_final(RESULT_PAGE))
        rows = parse_result(RESULT_PAGE)
        self.assertEqual(len(rows), 2)
        win = rows[0]
        self.assertEqual((win.rank, win.waku, win.umaban, win.horse_id, win.name), (1, 8, 17, "2021105143", "ダノンデサイル"))
        self.assertEqual((win.jockey, win.time, win.ninki, win.odds, win.last3f), ("戸崎圭", "1:56.7", 4, 10.8, 32.9))
        self.assertEqual((win.passing, win.body_weight, win.weight_diff), ([14, 16, 16], 516, -4))
        self.assertIsNone(rows[1].rank)
        self.assertEqual(rows[1].rank_text, "取消")

    def test_win_odds(self):
        payload = json.dumps({"status": "result", "data": {"odds": {"1": {"01": ["2.3", "0.0", "1"], "02": ["---.-", "0.0", "**"]}}}})
        self.assertEqual(parse_win_odds(payload), {1: (2.3, 1), 2: (None, None)})
        self.assertEqual(parse_win_odds("not json"), {})


class PaceTests(unittest.TestCase):
    def test_style_prefers_label_and_falls_back_to_position(self):
        self.assertEqual(P.runner_style(1, "差", [0.0, 0.1]).style, "差し")
        self.assertEqual(P.runner_style(2, "", [0.0, 0.05]).style, "逃げ")
        labelled_only = P.runner_style(3, "追", [])
        self.assertEqual((labelled_only.style, labelled_only.position, labelled_only.runs_used), ("追込", 0.9, 0))
        self.assertIsNone(P.runner_style(4, "", [None]).style)

    def test_pace_call(self):
        def field(nige, senko, others):
            styles = [P.RunnerStyle(i, "逃げ", 0.0, 3) for i in range(nige)]
            styles += [P.RunnerStyle(100 + i, "先行", 0.2, 3) for i in range(senko)]
            styles += [P.RunnerStyle(200 + i, "差し", 0.6, 3) for i in range(others)]
            return P.call_pace(styles)

        self.assertEqual(field(3, 2, 9).pace, "ハイ")
        self.assertEqual(field(2, 4, 8).pace, "ハイ")
        self.assertEqual(field(0, 5, 9).pace, "スロー")
        self.assertEqual(field(1, 2, 11).pace, "スロー")
        self.assertEqual(field(1, 5, 8).pace, "ミドル")
        self.assertEqual(field(1, 5, 8).favoured, ("先行", "差し"))
        unknown = P.call_pace([P.RunnerStyle(i, None, None, 0) for i in range(10)] + [P.RunnerStyle(99, "逃げ", 0.0, 1)])
        self.assertIsNone(unknown.pace)

    def test_formation_spreads_close_runners_over_lanes(self):
        styles = [P.RunnerStyle(1, "逃げ", 0.0, 3), P.RunnerStyle(2, "逃げ", 0.01, 3), P.RunnerStyle(3, "差し", 0.6, 3)]
        placed = {p["umaban"]: p for p in P.formation(styles)}
        self.assertNotEqual(placed[1]["lane"], placed[2]["lane"])
        self.assertEqual(placed[3]["lane"], 0)
        self.assertGreater(placed[1]["x"], placed[3]["x"])


class RankTests(unittest.TestCase):
    def test_grades(self):
        self.assertEqual([R.grade_for(p) for p in (1.0, 0.9, 0.75, 0.5, 0.3, 0.2, 0.0, None)], ["S", "A", "B", "C", "D", "E", "F", None])

    def test_percentile_handles_ties(self):
        scale = R.Percentiles([1, 2, 2, 3])
        self.assertEqual(scale(1), 0.0)
        self.assertEqual(scale(3), 1.0)
        self.assertEqual(scale(2), 0.5)
        self.assertIsNone(scale(None))

    def test_debut_runner_has_no_history_ranks(self):
        veteran = {"HorseStartsBefore": "5", "Last3MaxSpeedFig": "10", "HorseElo": "1550", "SpeedFigTrend": "3", "JockeyWinRateSmoothBefore": "0.1"}
        debut = {"HorseStartsBefore": "0", "Last3MaxSpeedFig": "", "HorseElo": "1500", "SpeedFigTrend": "", "JockeyWinRateSmoothBefore": "0.05"}
        scales = R.build_scales([veteran, debut])
        params = {p.key: p for p in R.params_for(debut, scales)}
        self.assertIsNone(params["speed"].grade)
        self.assertIsNone(params["stable"].grade)
        self.assertEqual(params["team"].grade, "F")  # riders and trainers are rated for debut runners too
        self.assertEqual(R.form_for(debut, scales), ("未知", None))
        self.assertEqual(R.form_for(veteran, scales)[0], "普通")


class PreviewTests(unittest.TestCase):
    def test_find_package_prefers_env_then_scans(self):
        import preview_predictions as preview

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            old = root / "weekend_old"
            new = root / "weekend_new"
            for path, key in ((old, "2026121206050301"), (new, "2026121306050401")):
                path.mkdir()
                (path / "racekeys_weekend.txt").write_text(key + "\n", encoding="utf-8")
            self.assertEqual(preview.find_package(str(old), root, date(2026, 12, 12)), old)
            self.assertEqual(preview.find_package(str(old), root, date(2026, 12, 13)), new)
            self.assertIsNone(preview.find_package(None, root, date(2026, 12, 14)))


if __name__ == "__main__":
    unittest.main()


class RaceDayTests(unittest.TestCase):
    def test_only_days_with_races_are_listed(self):
        from dashboard import data as D

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Collector folder on a weekday: race list only, no races.
            (root / "netkeiba_archive" / "20261215").mkdir(parents=True)
            (root / "netkeiba_archive" / "20261215" / "race_list_083057.html").write_text("x", encoding="utf-8")
            # Runner folder of a day the package did not cover: state only.
            (root / "raceday" / "20261206" / "state").mkdir(parents=True)
            # A real race day.
            (root / "netkeiba_archive" / "20261213" / "202606050401").mkdir(parents=True)
            (root / "raceday" / "20261212" / "output").mkdir(parents=True)
            (root / "raceday" / "20261212" / "output" / "predictions_20261212_2026121206050401.csv").write_text("RaceKey\n", encoding="utf-8")
            old = D.DATA
            D.DATA = root
            try:
                self.assertEqual(D.available_days(), [date(2026, 12, 13), date(2026, 12, 12)])
            finally:
                D.DATA = old


class MissingPackageTests(unittest.TestCase):
    def test_only_weekend_days_without_package_are_reported(self):
        from datetime import datetime
        from unittest import mock

        try:
            from dashboard import app as A
        except ImportError as exc:  # fastapi/jinja2 live in the dashboard venv only
            self.skipTest(f"dashboard deps missing: {exc}")

        with mock.patch.object(A.D, "package_for", return_value=None):
            fri_evening = datetime(2026, 12, 25, 19, 0, tzinfo=A.JST)
            self.assertEqual([d.isoformat() for d in A.missing_weekend_packages(fri_evening)], ["2026-12-26", "2026-12-27"])
            self.assertEqual(A.missing_weekend_packages(datetime(2026, 12, 23, 12, 0, tzinfo=A.JST)), [])
            self.assertEqual(len(A.missing_weekend_packages(datetime(2026, 12, 27, 9, 0, tzinfo=A.JST))), 1)
        with mock.patch.object(A.D, "package_for", return_value=object()):
            self.assertEqual(A.missing_weekend_packages(datetime(2026, 12, 26, 9, 0, tzinfo=A.JST)), [])
