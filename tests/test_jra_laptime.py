import importlib.util
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "jra_laptime" / "fetch_laptime.py"
spec = importlib.util.spec_from_file_location("fetch_laptime", SCRIPT)
lap = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lap)


def asahi_hai():
    # First two rows of the 2026 朝日杯FS sheet.
    return {
        "segments": ["200m", "400m", "600m", "800m", "1000m", "1200m", "1400m", "1600m"],
        "halon": [12.4, 10.9, 11.2, 11.7, 11.9, 12.1, 11.5, 12.0],
        "horses": [
            {"finish": 1, "umaban": 13, "laps": [12.9, 11.0, 11.4, 11.6, 11.7, 12.0, 11.1, 12.0],
             "time": "1:33.7", "first_3f": 35.3, "last_3f": 35.1, "last_2f": 23.1},
            {"finish": 2, "umaban": 18, "laps": [13.4, 11.2, 11.4, 11.7, 11.3, 11.8, 11.0, 12.2],
             "time": "1:34.0", "first_3f": 36.0, "last_3f": 35.0, "last_2f": 23.2},
        ],
    }


class LapTimeTests(unittest.TestCase):
    def test_race_id_from_file_name(self):
        self.assertEqual(lap.race_id(Path("lap_2026-05hanshin06_11.pdf")), "202609050611")
        self.assertEqual(lap.race_id(Path("lap_2026-05tokyo08_12.pdf")), "202605050812")
        self.assertIsNone(lap.race_id(Path("lap_2026-05moon01_11.pdf")))

    def test_consistent_sheet_passes(self):
        self.assertEqual(lap.check(asahi_hai()), [])

    def test_misread_digit_is_caught(self):
        data = asahi_hai()
        data["horses"][0]["laps"][6] = 17.1  # 11.1 read as 17.1
        problems = lap.check(data)
        self.assertTrue(any("13番" in p for p in problems), problems)

    def test_missing_lap_is_caught(self):
        data = asahi_hai()
        data["horses"][1]["laps"].pop()
        self.assertTrue(lap.check(data))

    def test_scratched_horse_without_laps_is_allowed(self):
        data = asahi_hai()
        data["horses"].append({"finish": None, "umaban": 7, "laps": []})
        self.assertEqual(lap.check(data), [])

    def test_time_parsing(self):
        self.assertAlmostEqual(lap.seconds("1:33.7"), 93.7)
        self.assertAlmostEqual(lap.seconds("0:58.6"), 58.6)
        self.assertIsNone(lap.seconds(None))


if __name__ == "__main__":
    unittest.main()
