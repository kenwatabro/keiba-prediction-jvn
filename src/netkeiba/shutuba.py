"""Parse netkeiba entry pages (shutuba.html) into JRA-VAN style RA/SE columns.

The mapping targets the columns used in prediction_base_weekend.csv so that a
netkeiba-derived card can be compared with, and later replace, the JV-Link card.
Code tables were derived from JRA-VAN code definitions and checked against a
JV-Link package for the same races (see scripts/mini_raceday/compare_netkeiba_card.py).
Fields netkeiba does not show on the free entry page (Blinker, HinsyuCD,
KeiroCD, BanusiCode) are not produced here.
"""

import html
import re
from dataclasses import dataclass
from datetime import date


GRADE_ICON_TO_CD = {
    "1": "A",  # G1
    "2": "B",  # G2
    "3": "C",  # G3
    "15": "L",  # Listed
}
JYURYO_TO_CD = {"ハンデ": "1", "別定": "2", "馬齢": "3", "定量": "4"}
CLASS_TO_JYOKEN_CD = {
    "新馬": "701",
    "未出走": "702",
    "未勝利": "703",
    "１勝クラス": "5",
    "２勝クラス": "10",
    "３勝クラス": "16",
    "オープン": "999",
}
SEX_TO_CD = {"牡": "1", "牝": "2", "セ": "3"}
TOZAI_TO_CD = {"美浦": "1", "栗東": "2", "地方": "3", "海外": "4"}
MINARAI_MARK_TO_CD = {"☆": "1", "△": "2", "▲": "3", "★": "4", "◇": "9"}
HORSE_MARKS_TO_UMAKIGO_CD = {
    frozenset(): "0",
    frozenset({"Icon_MaruChi"}): "5",
    frozenset({"Icon_MaruGai"}): "6",
    frozenset({"Icon_MaruChi", "Icon_MaruGai"}): "11",
}
# (surface, direction, inner/outer) -> TrackCD for flat races.
FLAT_TRACK_TO_CD = {
    ("芝", "直線", ""): "10",
    ("芝", "左", ""): "11",
    ("芝", "左", "外"): "12",
    ("芝", "左", "内2周"): "15",
    ("芝", "左", "外2周"): "16",
    ("芝", "右", ""): "17",
    ("芝", "右", "外"): "18",
    ("芝", "右", "内2周"): "21",
    ("芝", "右", "外2周"): "22",
    ("ダ", "左", ""): "23",
    ("ダ", "右", ""): "24",
    ("ダ", "直線", ""): "29",
}
JUMP_TRACK_TO_CD = {
    ("芝", "ダート"): "52",
}
GENERIC_RACE_NAME = re.compile(r"^\d歳(以上)?(障害)?(新馬|未出走|未勝利|\d勝クラス|オープン)$")
YOUBI_TO_CD = {5: "1", 6: "2"}  # Saturday, Sunday


@dataclass(frozen=True)
class ParsedCard:
    race: dict[str, object]
    horses: list[dict[str, object]]


def strip_tags(text: str) -> str:
    text = html.unescape(re.sub(r"<[^>]+>", " ", text)).replace("\xa0", " ")
    return re.sub(r"\s+", " ", text).strip()


def _first(pattern: str, text: str, flags: int = re.DOTALL) -> str | None:
    match = re.search(pattern, text, flags)
    return match.group(1) if match else None


def race_id_to_race_key(race_id: str, race_date: date) -> str:
    return f"{race_id[:4]}{race_date:%m%d}{race_id[4:]}"


def parse_track(course_text: str) -> dict[str, object]:
    """Parse '芝1600m 右 外 A', 'ダ1200m 右' or '障2970m 芝 ダート'."""
    result: dict[str, object] = {"Kyori": None, "TrackCD": None, "CourseKubunCD": None, "Surface": None}
    match = re.match(r"(芝|ダ|障)(\d+)m\s*(.*)", course_text.strip())
    if not match:
        return result
    surface, distance, rest = match.groups()
    tokens = rest.split()
    result["Kyori"] = int(distance)
    result["Surface"] = surface
    if tokens and re.fullmatch(r"[A-E]", tokens[-1]):
        result["CourseKubunCD"] = tokens.pop()
    if surface == "障":
        result["TrackCD"] = JUMP_TRACK_TO_CD.get(tuple(tokens[:2]))
        return result
    direction = tokens[0] if tokens else ""
    layout = "".join(tokens[1:])
    result["TrackCD"] = FLAT_TRACK_TO_CD.get((surface, direction, layout))
    return result


def parse_conditions(data02: str) -> dict[str, object]:
    """Parse RaceData02 such as '5回 中山 3日目 サラ系３歳以上 ２勝クラス (混)[指] 定量 16頭 本賞金:...'."""
    result: dict[str, object] = {}
    kai = _first(r"(\d+)回", data02)
    nichi = _first(r"(\d+)日目", data02)
    result["Kaiji"] = int(kai) if kai else None
    result["Nichiji"] = int(nichi) if nichi else None
    age_text = _first(r"(?:サラ系|障害)([２３４2-4])歳(以上)?", data02)
    age_above = bool(re.search(r"(?:サラ系|障害)[２３４2-4]歳以上", data02))
    age = int(age_text.translate(str.maketrans("２３４", "234"))) if age_text else None
    class_cd = None
    for label, code in CLASS_TO_JYOKEN_CD.items():
        if label in data02:
            class_cd = code
            break
    jyoken = {f"JyokenCD{i}": "0" for i in range(1, 6)}
    if age is not None and class_cd is not None:
        first_slot = {2: 1, 3: 2, 4: 3}[age]
        last_slot = 4 if age_above else first_slot
        for slot in range(first_slot, last_slot + 1):
            jyoken[f"JyokenCD{slot}"] = class_cd
        jyoken["JyokenCD5"] = class_cd
    result.update(jyoken)
    result["JyuryoCD"] = next((code for label, code in JYURYO_TO_CD.items() if label in data02), None)
    tosu = _first(r"(\d+)頭", data02)
    result["TorokuTosu"] = int(tosu) if tosu else None
    honsyokin = _first(r"本賞金:([\d,]+)万円", data02)
    if honsyokin:
        values = [int(value) for value in honsyokin.split(",")]
        for index, value in enumerate(values[:5], start=1):
            result[f"Honsyokin{index}"] = value * 100  # JRA-VAN stores hundreds of yen
    result["IsJump"] = "障害" in data02
    return result


def parse_horse_row(block: str) -> dict[str, object] | None:
    umaban = _first(r'<td class="Umaban\d*[^"]*">\s*(\d+)\s*</td>', block)
    if umaban is None:
        return None
    waku = _first(r'<td class="Waku\d*[^"]*">\s*(?:<span>)?\s*(\d+)', block)
    horse_info = _first(r'<td class="HorseInfo[^"]*">(.*?)</td>', block) or ""
    ketto = _first(r"/horse/(\d{10})", horse_info)
    bamei = _first(r'<span class="HorseName">.*?title="([^"]+)"', horse_info)
    marks = re.findall(r"Icon_HorseMark\s+(Icon_\w+)", horse_info)
    # Scratched rows (class "HorseList Cancel") use different cell classes, so match loosely.
    sex_age = strip_tags(
        _first(r'<td class="Barei[^"]*">(.*?)</td>', block) or _first(r'<span class="Age">(.*?)</span>', block) or ""
    )
    cells = [strip_tags(cell) for cell in re.findall(r"<td[^>]*>(.*?)</td>", block, flags=re.DOTALL)]
    futan = next((cell for cell in cells if re.fullmatch(r"\d{2}\.\d", cell)), "")
    jockey_td = _first(r'<td class="[^"]*\bJockey\b[^"]*">(.*?)</td>', block) or ""
    jockey_code = _first(r"/jockey/(?:result/recent/)?(\w+)/", jockey_td)
    jockey_text = strip_tags(jockey_td)
    minarai_mark = _first(r"^([☆△▲★◇])", jockey_text)
    trainer_td = _first(r'<td class="[^"]*\bTrainer\b[^"]*">(.*?)</td>', block) or ""
    trainer_code = _first(r"/trainer/(?:result/recent/)?(\w+)/", trainer_td)
    tozai = strip_tags(_first(r'<span class="Label\d*">(.*?)</span>', trainer_td) or "")
    weight_text = strip_tags(_first(r'<td class="Weight">(.*?)</td>', block) or "").replace(" ", "")
    weight_match = re.search(r"(\d{3})\(([+-]?\d+)\)", weight_text)
    row_class = _first(r'<tr class="([^"]+)"', block) or ""

    def code_int(value: str | None) -> int | None:
        return int(value) if value and value.isdigit() else None

    return {
        "Wakuban": int(waku) if waku else None,
        "Umaban": int(umaban),
        "KettoNum": ketto,
        "Bamei": html.unescape(bamei) if bamei else None,
        "UmaKigoCD": HORSE_MARKS_TO_UMAKIGO_CD.get(frozenset(marks)),
        "SexCD": SEX_TO_CD.get(sex_age[:1]),
        "Barei": int(sex_age[1:]) if sex_age[1:].isdigit() else None,
        "Futan": int(round(float(futan) * 10)) if re.fullmatch(r"\d+(\.\d)?", futan) else None,
        "KisyuCode": code_int(jockey_code),
        "MinaraiCD": MINARAI_MARK_TO_CD.get(minarai_mark or "", "0"),
        "ChokyosiCode": code_int(trainer_code),
        "TozaiCD": TOZAI_TO_CD.get(tozai),
        "BaTaijyu": int(weight_match.group(1)) if weight_match else None,
        "ZogenSa": int(weight_match.group(2)) if weight_match else None,
        "Cancelled": int("Cancel" in row_class),
        "NetkeibaJockeyName": jockey_text.lstrip("☆△▲★◇ "),
        "NetkeibaHorseMarks": ",".join(marks),
    }


def parse_shutuba(page: str, race_id: str, race_date: date) -> ParsedCard:
    data01 = strip_tags(_first(r'<div class="RaceData01">(.*?)</div>', page) or "")
    data02 = strip_tags(_first(r'<div class="RaceData02">(.*?)</div>', page) or "")
    race_name_html = _first(r'<h1 class="RaceName">(.*?)</h1>', page) or ""
    race_name = strip_tags(race_name_html)
    grade_icons = re.findall(r"Icon_GradeType(\d+)", race_name_html)

    race: dict[str, object] = {
        "RaceKey": race_id_to_race_key(race_id, race_date),
        "RaceDate": race_date.isoformat(),
        "NetkeibaRaceId": race_id,
        "JyoCD": race_id[4:6],
        "RaceNum": int(race_id[10:12]),
        "YoubiCD": YOUBI_TO_CD.get(race_date.weekday()),
        "RaceName": race_name,
    }
    post_match = re.search(r"(\d{1,2}):(\d{2})発走", data01)
    race["HassoTime"] = int(post_match.group(1)) * 100 + int(post_match.group(2)) if post_match else None
    course_text = _first(r"/\s*(?:-->\s*)?((?:芝|ダ|障)\d+m[^/]*)", data01) or ""
    race.update(parse_track(course_text))
    race.update(parse_conditions(data02))
    grade = next((GRADE_ICON_TO_CD[icon] for icon in grade_icons if icon in GRADE_ICON_TO_CD), None)
    if grade is None and race_name and not GENERIC_RACE_NAME.match(race_name):
        grade = "E"  # named non-graded race (特別競走)
    race["GradeCD"] = grade
    baba = _first(r"馬場:(\S+)", data01)
    race["NetkeibaBaba"] = baba
    race["NetkeibaData01"] = data01
    race["NetkeibaData02"] = data02

    horses = []
    for block in re.findall(r'<tr class="HorseList[^"]*".*?</tr>', page, flags=re.DOTALL):
        row = parse_horse_row(block)
        if row is not None:
            horses.append(row)
    return ParsedCard(race=race, horses=horses)
