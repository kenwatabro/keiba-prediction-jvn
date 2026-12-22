#!/usr/bin/env python3
"""Collect JRA's per-horse lap times (各馬ラップタイム) into CSV.

Since the 2026 Japan Cup, JRA posts per-horse sectional times from its tracking system the
day after GI races: https://www.jra.go.jp/datafile/seiseki/laptime/
They come only as scanned PDFs (one JPEG per page, no text layer), so this script:

  1. lists the PDFs on the index and year pages and downloads the new ones to data/jra_laptime/raw/,
  2. renders page 1 to PNG with pdftoppm,
  3. has Claude Code headless (`claude -p`, Read tool only) transcribe the table to JSON,
  4. checks the numbers against each other (laps add up to the time, 前半3F/上がり3F are lap sums),
  5. writes data/jra_laptime/<race_id>.json and rebuilds data/jra_laptime/laps.csv.

A race whose transcription fails the checks is retried once, then left in failed.json for a
person to look at; the raw PDF is always kept. The data is reference-only per JRA (GNSS-based,
can contain errors) and is not the official record, except 走破タイム/上がり3F/ハロンタイム.

  python3 scripts/jra_laptime/fetch_laptime.py            # fetch new + extract pending
  python3 scripts/jra_laptime/fetch_laptime.py --no-fetch # only extract what is downloaded
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import re
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "jra_laptime"
RAW = OUT / "raw"
PNG = OUT / "png"
BASE = "https://www.jra.go.jp/datafile/seiseki/laptime/"
UA = "Mozilla/5.0"  # JRA answers 403 to non-browser user agents
PDF_RE = re.compile(r'href="(\d{4}/lap_[\w-]+\.pdf)"')
NAME_RE = re.compile(r"lap_(\d{4})-(\d{2})([a-z]+)(\d{2})_(\d{2})\.pdf$")
VENUES = {
    "sapporo": "01", "hakodate": "02", "fukushima": "03", "niigata": "04", "tokyo": "05",
    "nakayama": "06", "chukyo": "07", "kyoto": "08", "hanshin": "09", "kokura": "10",
}
FIELDS = [
    "race_id", "date", "race_name", "distance", "finish", "umaban", "horse", "time",
    "first_3f", "pass_1000", "last_4f", "last_3f", "last_2f", "vmax_first", "vmax_last", "laps",
]

PROMPT = """\
{png} を Read ツールで開いてください。JRA の「各馬ラップタイムデータ」の表の画像です。
表を読み取り、次の形の JSON だけを出力してください（前置き・コードフェンス・説明は不要）。

{{"date": "YYYY-MM-DD", "race_num": 11, "race_name": "第78回 朝日杯フューチュリティステークス（GI）",
  "distance": 1600, "surface": "芝",
  "segments": ["200m", "400m", ...],          // 区間ラップ列の見出しそのまま、左から順に
  "halon": [12.4, 10.9, ...],                 // 下段「ハロンタイム（公式記録）」の大きい数字
  "horses": [
    {{"finish": 1, "umaban": 13, "horse": "シェフサーデ", "laps": [12.9, 11.0, ...],
      "time": "1:33.7", "first_3f": 35.3, "pass_1000": "0:58.6", "last_4f": 46.8,
      "last_3f": 35.1, "last_2f": 23.1, "vmax_first": 66.5, "vmax_last": 65.1}}
  ]}}

- 着順の列が「中止」「除外」などの数字でない馬は finish を null にし、空欄の値は null にしてください。
- 数字は画像どおりに写し、推測で埋めないでください。全頭を上から順に出してください。
"""


def find_claude() -> str | None:
    found = shutil.which("claude")
    if found:
        return found
    nvm = Path.home() / ".nvm" / "versions" / "node"
    candidates = sorted(nvm.glob("*/bin/claude")) if nvm.exists() else []
    return str(candidates[-1]) if candidates else None


def get(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return resp.read()


def list_pdfs(today: dt.date) -> list[str]:
    pages = [BASE + "index.html", BASE + f"{today.year}.html"]
    if today.month == 1:
        pages.append(BASE + f"{today.year - 1}.html")
    found: set[str] = set()
    for page in pages:
        try:
            found.update(PDF_RE.findall(get(page).decode("utf-8", "replace")))
        except Exception as exc:  # a missing year page is normal early in January
            print(f"skip {page}: {exc}", file=sys.stderr)
    return sorted(found)


def fetch_new(today: dt.date) -> list[Path]:
    RAW.mkdir(parents=True, exist_ok=True)
    new = []
    for rel in list_pdfs(today):
        dest = RAW / Path(rel).name
        if dest.exists():
            continue
        dest.write_bytes(get(BASE + rel))
        print(f"downloaded {dest.name}")
        new.append(dest)
        time.sleep(2)
    return new


def race_id(pdf: Path) -> str | None:
    """lap_2026-05hanshin06_11.pdf -> 202609050611 (netkeiba race id: year venue kai day race)."""
    m = NAME_RE.search(pdf.name)
    if not m or m.group(3) not in VENUES:
        return None
    year, kai, venue, day, race = m.groups()
    return f"{year}{VENUES[venue]}{kai}{day}{race}"


def render(pdf: Path) -> Path:
    PNG.mkdir(parents=True, exist_ok=True)
    stem = PNG / pdf.stem
    png = stem.with_suffix(".png")
    if not png.exists():
        subprocess.run(["pdftoppm", "-r", "150", "-f", "1", "-l", "1", "-singlefile", "-png", str(pdf), str(stem)], check=True)
    return png


def seconds(value) -> float | None:
    if value is None or value == "":
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip()
    if ":" in text:
        m, s = text.split(":", 1)
        return int(m) * 60 + float(s)
    return float(text)


def check(data: dict) -> list[str]:
    """Problems with a transcription; empty when the numbers agree with each other."""
    problems = []
    segs = data.get("segments") or []
    horses = data.get("horses") or []
    if not segs or not horses:
        return ["no segments or horses"]
    halon = data.get("halon") or []
    if halon and len(halon) != len(segs):
        problems.append(f"halon has {len(halon)} values for {len(segs)} segments")
    finishes = [h.get("finish") for h in horses if h.get("finish") is not None]
    if finishes != sorted(finishes):
        problems.append("finish order not ascending")
    for h in horses:
        who = f"{h.get('umaban')}番"
        laps = h.get("laps") or []
        if h.get("finish") is None and not laps:
            continue
        if len(laps) != len(segs):
            problems.append(f"{who}: {len(laps)} laps for {len(segs)} segments")
            continue
        if any(not (9.0 <= float(x) <= 16.0) for x in laps[1:]) or not (5.0 <= float(laps[0]) <= 16.0):
            problems.append(f"{who}: lap out of range {laps}")
        total = seconds(h.get("time"))
        if total is not None and abs(sum(map(float, laps)) - total) > 0.35:
            problems.append(f"{who}: laps sum {sum(map(float, laps)):.1f} vs time {total}")
        # 前半3F is the first 600m, so it lines up with lap sums only when every segment is 200m.
        if all(s.endswith("00m") and int(s[:-1]) % 200 == 0 for s in segs):
            f3 = seconds(h.get("first_3f"))
            if f3 is not None and abs(sum(map(float, laps[:3])) - f3) > 0.25:
                problems.append(f"{who}: first 3 laps {sum(map(float, laps[:3])):.1f} vs 前半3F {f3}")
        l3 = seconds(h.get("last_3f"))
        if l3 is not None and abs(sum(map(float, laps[-3:])) - l3) > 0.35:
            problems.append(f"{who}: last 3 laps {sum(map(float, laps[-3:])):.1f} vs 上がり3F {l3}")
        l2 = seconds(h.get("last_2f"))
        if l2 is not None and abs(sum(map(float, laps[-2:])) - l2) > 0.25:
            problems.append(f"{who}: last 2 laps {sum(map(float, laps[-2:])):.1f} vs 上がり2F {l2}")
    return problems


def transcribe(png: Path, timeout: int) -> dict:
    # Resolved per call: the CLI updates itself and its path can vanish for a moment.
    claude = find_claude()
    if not claude:
        raise RuntimeError("claude CLI not found")
    prompt = PROMPT.format(png=png.relative_to(ROOT))
    cmd = [claude, "-p", "--allowedTools", "Read", "--disallowedTools",
           "Bash,Edit,Write,NotebookEdit,WebFetch,WebSearch,Grep,Glob", "--output-format", "text"]
    result = subprocess.run(cmd, input=prompt, cwd=ROOT, capture_output=True, text=True, timeout=timeout)
    text = result.stdout.strip()
    if result.returncode != 0 or not text:
        raise RuntimeError(f"claude failed ({result.returncode}): {result.stderr.strip()[:500]}")
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < 0:
        raise RuntimeError(f"no JSON in answer: {text[:300]}")
    return json.loads(text[start:end + 1])


def rebuild_csv() -> int:
    rows = []
    for path in sorted(OUT.glob("2*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        segs = data["segments"]
        for h in data["horses"]:
            laps = h.get("laps") or []
            row = {k: h.get(k) for k in FIELDS if k in h}
            row.update(race_id=path.stem, date=data.get("date"), race_name=data.get("race_name"),
                       distance=data.get("distance"), laps=";".join(f"{s}={x}" for s, x in zip(segs, laps)))
            rows.append(row)
    with (OUT / "laps.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--no-fetch", action="store_true", help="Do not contact JRA; only extract downloaded PDFs.")
    parser.add_argument("--timeout", type=int, default=600)
    args = parser.parse_args(argv)

    OUT.mkdir(parents=True, exist_ok=True)
    if not args.no_fetch:
        fetch_new(dt.date.today())

    pending = [(pdf, rid) for pdf in sorted(RAW.glob("*.pdf")) if (rid := race_id(pdf)) and not (OUT / f"{rid}.json").exists()]
    failed: dict[str, list[str]] = {}
    if pending:
        for pdf, rid in pending:
            problems: list[str] = []
            for attempt in (1, 2):
                try:
                    data = transcribe(render(pdf), args.timeout)
                    problems = check(data)
                except Exception as exc:
                    problems = [str(exc)]
                if not problems:
                    data["source_pdf"] = pdf.name
                    (OUT / f"{rid}.json").write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
                    print(f"{rid}: {len(data['horses'])} horses ({data.get('race_name')})")
                    break
                print(f"{rid}: attempt {attempt} rejected: {problems[:5]}", file=sys.stderr)
                if attempt == 1:
                    time.sleep(60)
            if problems:
                failed[pdf.name] = problems
    (OUT / "failed.json").write_text(json.dumps(failed, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"laps.csv: {rebuild_csv()} rows, {len(failed)} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
