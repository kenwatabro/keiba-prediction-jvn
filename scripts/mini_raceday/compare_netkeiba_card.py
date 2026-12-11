"""Compare a netkeiba-derived race card with a JV-Link weekend package.

Used during the JRA-VAN / netkeiba parallel run to measure how well the
netkeiba parser and code mappings reproduce the JV-Link card columns.

Accepts either the collector archive layout (<day_dir>/<race_id>/shutuba_*.html,
latest snapshot per race) or a flat directory of <race_id>.html files.
"""

import argparse
import json
import sys
from datetime import date, datetime
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from netkeiba.shutuba import parse_shutuba  # noqa: E402


RACE_COLUMNS = [
    "JyoCD", "Kaiji", "Nichiji", "RaceNum", "YoubiCD", "GradeCD", "JyuryoCD",
    "JyokenCD1", "JyokenCD2", "JyokenCD3", "JyokenCD4", "JyokenCD5",
    "Kyori", "TrackCD", "CourseKubunCD", "HassoTime", "TorokuTosu",
]
HORSE_COLUMNS = [
    "Wakuban", "KettoNum", "UmaKigoCD", "SexCD", "Barei", "TozaiCD",
    "ChokyosiCode", "Futan", "KisyuCode", "MinaraiCD",
]
NOT_ON_FREE_CARD = ["Blinker", "HinsyuCD", "KeiroCD", "BanusiCode"]


def normalize(value: object) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    text = str(value).strip()
    if text.lower() in {"nan", "none", "<na>"}:
        return ""
    try:
        number = float(text)
    except ValueError:
        return text
    return str(int(number)) if number.is_integer() else text


def find_pages(html_dir: Path, snapshot: str = "earliest") -> dict[str, Path]:
    pages: dict[str, Path] = {}
    for path in sorted(html_dir.glob("*.html")):
        if path.stem.isdigit() and len(path.stem) == 12:
            pages[path.stem] = path
    for race_dir in sorted(p for p in html_dir.iterdir() if p.is_dir() and p.name.isdigit()):
        snapshots = sorted(race_dir.glob("shutuba_*.html"), key=lambda p: p.name.rsplit("_", 1)[-1])
        if snapshots:
            pages[race_dir.name] = snapshots[0] if snapshot == "earliest" else snapshots[-1]
    return pages


def build_netkeiba_card(html_dir: Path, race_date: date, snapshot: str = "earliest") -> pd.DataFrame:
    rows = []
    for race_id, path in find_pages(html_dir, snapshot).items():
        card = parse_shutuba(path.read_text(encoding="utf-8", errors="replace"), race_id, race_date)
        for horse in card.horses:
            rows.append({**card.race, **horse})
    return pd.DataFrame(rows)


def compare(package_base: pd.DataFrame, netkeiba: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    left = package_base.copy()
    left["Umaban"] = left["Umaban"].map(normalize)
    right = netkeiba.copy()
    right["Umaban"] = right["Umaban"].map(normalize)
    merged = left.merge(right, on=["RaceKey", "Umaban"], how="outer", suffixes=("_van", "_nk"), indicator=True)

    summary_rows = []
    mismatches = []
    for column in RACE_COLUMNS + HORSE_COLUMNS:
        van_col, nk_col = f"{column}_van", f"{column}_nk"
        if van_col not in merged or nk_col not in merged:
            summary_rows.append({"column": column, "level": "race" if column in RACE_COLUMNS else "horse", "status": "missing column"})
            continue
        both = merged[merged["_merge"] == "both"]
        van = both[van_col].map(normalize)
        nk = both[nk_col].map(normalize)
        equal = van == nk
        unmapped = nk == ""
        summary_rows.append(
            {
                "column": column,
                "level": "race" if column in RACE_COLUMNS else "horse",
                "rows": int(len(both)),
                "match": int(equal.sum()),
                "match_rate": round(float(equal.mean()), 4) if len(both) else None,
                "netkeiba_blank": int(unmapped.sum()),
                "examples": "; ".join(
                    f"{v}->{n}" for v, n in pd.DataFrame({"v": van[~equal], "n": nk[~equal]}).value_counts().head(5).index
                ),
            }
        )
        for index in both.index[~equal.values]:
            mismatches.append(
                {
                    "RaceKey": both.at[index, "RaceKey"],
                    "Umaban": both.at[index, "Umaban"],
                    "column": column,
                    "van": van.at[index],
                    "netkeiba": nk.at[index],
                }
            )
    coverage = merged["_merge"].value_counts().to_dict()
    summary = pd.DataFrame(summary_rows)
    summary.attrs["coverage"] = {str(k): int(v) for k, v in coverage.items()}
    return summary, pd.DataFrame(mismatches)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package-dir", default=None, help="JV-Link package. Defaults to JRA_VAN_PACKAGE_DIR from --env-file.")
    parser.add_argument("--env-file", default=None, help="race-day.env used to resolve the active package.")
    parser.add_argument("--html-dir", default=None, help="Collector day directory or flat <race_id>.html directory.")
    parser.add_argument("--archive-root", default=str(PROJECT_ROOT / "data" / "netkeiba_archive"), help="Collector archive root used when --html-dir is omitted.")
    parser.add_argument("--date", default=datetime.now().date().isoformat(), help="Race date YYYY-MM-DD. Defaults to today.")
    parser.add_argument("--snapshot", choices=["earliest", "latest"], default="earliest", help="Which collector snapshot to compare. earliest is closest to the Friday package.")
    parser.add_argument("--output-dir", default=None, help="Write CSVs here. Defaults to <html-dir>/compare when using the archive.")
    args = parser.parse_args()

    race_date = datetime.strptime(args.date.replace("-", ""), "%Y%m%d").date()
    if not args.package_dir and args.env_file:
        for line in Path(args.env_file).read_text(encoding="utf-8").splitlines():
            if line.startswith("JRA_VAN_PACKAGE_DIR="):
                args.package_dir = line.split("=", 1)[1].strip().strip("'\"")
    if not args.package_dir:
        raise SystemExit("Specify --package-dir or --env-file.")
    if not args.html_dir:
        args.html_dir = str(Path(args.archive_root) / f"{race_date:%Y%m%d}")
        if not args.output_dir:
            args.output_dir = str(Path(args.html_dir) / "compare")
    if not Path(args.html_dir).is_dir():
        print(f"No netkeiba pages for {race_date.isoformat()}: {args.html_dir}")
        return
    base = pd.read_csv(Path(args.package_dir) / "prediction_base_weekend.csv", dtype=str)
    base = base[base["RaceDate"] == race_date.isoformat()]
    if base.empty:
        print(f"Package {args.package_dir} has no rows for {race_date.isoformat()}; nothing to compare.")
        return
    netkeiba = build_netkeiba_card(Path(args.html_dir), race_date, args.snapshot)
    if netkeiba.empty:
        print(f"No parsable entry pages in {args.html_dir}.")
        return
    summary, mismatches = compare(base, netkeiba)

    print(f"coverage (rows by source): {json.dumps(summary.attrs['coverage'])}")
    print(summary.to_string(index=False))
    print(f"not on the free netkeiba card: {', '.join(NOT_ON_FREE_CARD)}")
    if args.output_dir:
        out = Path(args.output_dir)
        out.mkdir(parents=True, exist_ok=True)
        netkeiba.to_csv(out / f"netkeiba_card_{race_date:%Y%m%d}.csv", index=False)
        summary.to_csv(out / f"card_compare_summary_{race_date:%Y%m%d}.csv", index=False)
        mismatches.to_csv(out / f"card_compare_mismatches_{race_date:%Y%m%d}.csv", index=False)
        print(f"wrote {out}")


if __name__ == "__main__":
    main()
