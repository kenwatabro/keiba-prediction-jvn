import sys
import unittest
from datetime import date
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from netkeiba.shutuba import parse_conditions, parse_shutuba, parse_track  # noqa: E402


PAGE = """
<h1 class="RaceName">常総S<span class="Icon_GradeType Icon_GradeType16"></span></h1>
<div class="RaceData01">15:30発走 /<!-- --> 芝1800m 右&nbsp;A / 予報 稍 / 直線：弱向風</div>
<div class="RaceData02"><span>5回</span><span>中山</span><span>3日目</span><span>サラ系３歳以上</span><span>３勝クラス</span>
<span>(混)(特指)</span><span>定量</span><span>16頭</span><span>本賞金:1870,750,470,280,187万円</span></div>
<table>
<tr class="HorseList" id="tr_10">
<td class="Waku5 Txt_C"><span>5</span></td>
<td class="Umaban9 Txt_C">9</td>
<td class="CheckMark Horse_Select"></td>
<td class="HorseInfo"><div><div>
<span class="Icon_HorseMark Icon_MaruGai"></span><span class="Icon_HorseMark Icon_MaruChi"></span>
<span class="HorseName"><a href="https://db.netkeiba.com/horse/2022110061" title="ブレスドナイル">ブレスドナイル</a></span>
</div></div></td>
<td class="Barei Txt_C">牝4</td>
<td class="Txt_C">56.0</td>
<td class="Jockey"><a href="https://db.netkeiba.com/jockey/result/recent/01174/" title="岩田望">▲岩田望</a></td>
<td class="Trainer"><span class="Label1">美浦</span><a href="https://db.netkeiba.com/trainer/result/recent/01132/" title="金成">金成</a></td>
<td class="Weight">472<small>(+2)</small></td>
</tr>
<tr class="HorseList Cancel" id="tr_">
<td class="Waku6 Txt_C"><span>6</span></td>
<td class="Umaban6 Txt_C">10</td>
<td class="Cancel_Txt">取消</td>
<td class="HorseInfo"><div><div>
<span class="HorseName"><a href="https://db.netkeiba.com/horse/2023102082" title="ボーントゥウォリア">ボーントゥウォリア</a></span>
</div></div></td>
<td><span class="Age">牡3</span></td>
<td class="Cancel_NoData Txt_C">57.0</td>
<td class="Cancel_NoData Jockey"><a href="https://db.netkeiba.com/jockey/result/recent/01174/" title="岩田望">岩田望</a></td>
<td class="Trainer Cancel_NoData"><span class="Label2">栗東</span><a href="https://db.netkeiba.com/trainer/result/recent/01146/" title="奥村豊">奥村豊</a></td>
<td class="Cancel_NoData Txt_L"><span>--</span></td>
</tr>
</table>
"""


class ShutubaParserTests(unittest.TestCase):
    def test_race_level_columns_match_jv_codes(self):
        card = parse_shutuba(PAGE, "202606050311", date(2026, 12, 12))
        race = card.race
        self.assertEqual(race["RaceKey"], "2026121206050311")
        self.assertEqual((race["JyoCD"], race["Kaiji"], race["Nichiji"], race["RaceNum"]), ("06", 5, 3, 11))
        self.assertEqual(race["YoubiCD"], "1")
        self.assertEqual(race["HassoTime"], 1530)
        self.assertEqual((race["Kyori"], race["TrackCD"], race["CourseKubunCD"]), (1800, "17", "A"))
        self.assertEqual(race["GradeCD"], "E")
        self.assertEqual(race["JyuryoCD"], "4")
        self.assertEqual([race[f"JyokenCD{i}"] for i in range(1, 6)], ["0", "16", "16", "16", "16"])
        self.assertEqual(race["TorokuTosu"], 16)
        self.assertEqual(race["Honsyokin1"], 187000)

    def test_horse_rows_including_scratched_runner(self):
        horses = parse_shutuba(PAGE, "202606050311", date(2026, 12, 12)).horses
        first, scratched = horses
        self.assertEqual(first["KettoNum"], "2022110061")
        self.assertEqual(first["UmaKigoCD"], "11")
        self.assertEqual((first["SexCD"], first["Barei"], first["Futan"]), ("2", 4, 560))
        self.assertEqual((first["KisyuCode"], first["MinaraiCD"], first["ChokyosiCode"], first["TozaiCD"]), (1174, "3", 1132, "1"))
        self.assertEqual((first["BaTaijyu"], first["ZogenSa"], first["Cancelled"]), (472, 2, 0))
        self.assertEqual(scratched["Cancelled"], 1)
        self.assertEqual((scratched["SexCD"], scratched["Barei"], scratched["Futan"]), ("1", 3, 570))
        self.assertEqual((scratched["KisyuCode"], scratched["ChokyosiCode"], scratched["TozaiCD"]), (1174, 1146, "2"))

    def test_track_variants(self):
        self.assertEqual(parse_track("芝1600m 右 外 A")["TrackCD"], "18")
        self.assertEqual(parse_track("ダ1200m 左")["TrackCD"], "23")
        self.assertEqual(parse_track("障2970m 芝 ダート")["TrackCD"], "52")
        self.assertIsNone(parse_track("芝3600m 右 内→外")["TrackCD"])

    def test_two_year_old_and_open_conditions(self):
        two = parse_conditions("5回 中山 3日目 サラ系２歳 未勝利 [指] 馬齢 16頭")
        self.assertEqual([two[f"JyokenCD{i}"] for i in range(1, 6)], ["703", "0", "0", "0", "703"])
        self.assertEqual(two["JyuryoCD"], "3")
        jump = parse_conditions("5回 阪神 3日目 障害３歳以上 未勝利 (混) 定量 10頭")
        self.assertEqual([jump[f"JyokenCD{i}"] for i in range(1, 6)], ["0", "703", "703", "703", "703"])
        self.assertTrue(jump["IsJump"])


if __name__ == "__main__":
    unittest.main()
