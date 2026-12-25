import sys
import unittest
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from keibabook.chokyo import parse_sheet, parse_work  # noqa: E402

SHEET = """# 競馬ブック調教データ 2026-12-26 阪神

- 出典: https://s.keibabook.co.jp/cyuou/nittei/2026122601

## レース一覧（調教ページ表示に基づく）
1R 2歳未勝利 ダ1200

## 1R 2歳未勝利 ダ1200
- メイショウエポワス「攻め軽めも順調」→ 12/24栗P良 馬なり余力 14.0
- ペンタクルクイーン「立て直すもひと息」→ 12/22栗CW良 強めに追う 7F97.4-67.2-53.3-39.3-12.7 [6]
- エイシンヌケコージ「素軽さ出る」→ 12/23栗坂良 強めに追う 1回 52.9-38.8-26.0-13.5

## 7R 3歳以上2勝クラス ダ1800
- テイエムパイロット「連闘のため中間軽め」→ 直前分の追い切り表示なし（表示は（前回）のみ: 12/16栗CW稍 G前仕掛け 88.4-71.4-54.4-37.9-11.6 [9]）

## 11R 阪神カップ（GⅡ）
- ヤマニンアルリフラ「活気十分」→ 12/23栗P良 馬なり余力 71.0-55.5-40.2-11.4［9］
- シックスペンス「良化著しい」↗ 12/23美坂良 馬なり余力 53.7-39.1-25.3-11.9
"""


class ChokyoSheetTests(unittest.TestCase):
    def setUp(self):
        self.sheet = parse_sheet(SHEET)

    def test_header_and_races(self):
        self.assertEqual(self.sheet.day, date(2026, 12, 26))
        self.assertEqual(self.sheet.venue, "阪神")
        self.assertEqual(sorted(self.sheet.races), [1, 7, 11])
        self.assertEqual(len(self.sheet.races[1]), 3)

    def test_workouts(self):
        r1 = self.sheet.races[1]
        self.assertEqual(r1["メイショウエポワス"].work.times, [14.0])
        pen = r1["ペンタクルクイーン"].work
        self.assertEqual((pen.place, pen.going, pen.effort, pen.lane, pen.from_furlongs), ("栗CW", "良", "強めに追う", 6, 7))
        self.assertEqual(pen.text, "12/22栗CW良 強めに追う 7F97.4-67.2-53.3-39.3-12.7 [6]")
        slope = r1["エイシンヌケコージ"].work
        self.assertEqual((slope.place, slope.count, slope.last_1f), ("栗坂", 1, 13.5))

    def test_full_width_lane_and_arrow(self):
        r11 = self.sheet.races[11]
        self.assertEqual(r11["ヤマニンアルリフラ"].work.lane, 9)
        self.assertEqual(r11["シックスペンス"].arrow, "up")
        self.assertEqual(r11["ヤマニンアルリフラ"].arrow, "flat")

    def test_previous_only(self):
        horse = self.sheet.races[7]["テイエムパイロット"]
        self.assertTrue(horse.previous_only)
        self.assertEqual(horse.work.month_day, "12/16")
        self.assertEqual(horse.work.going, "稍")

    def test_escaped_markdown(self):
        sheet = parse_sheet(SHEET.replace("# ", "\\# ").replace("[6]", "\\[6\\]"))
        self.assertEqual(sheet.races[1]["ペンタクルクイーン"].work.lane, 6)

    def test_no_title(self):
        self.assertIsNone(parse_sheet("## 1R\n- A「b」→ 12/23栗坂良 馬なり余力 55.0-40.0-26.0-13.0"))
        self.assertIsNone(parse_work("直前分の追い切り表示なし"))


if __name__ == "__main__":
    unittest.main()
