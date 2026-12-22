"""Deterministic weekly review: how the model did, where it was wrong, and whether the data was complete.

Everything here is computed from the same files the dashboard reads (dashboard.data.load_day), so
the numbers match what the dashboard shows. No model is run and nothing is written except by the CLI.

Sections:
- score: the AI's top pick (◎) at 100 yen win bets, per day and for the week.
- calibration: predicted win probability bucket vs. actual win rate.
- market: log loss of the model vs. the final-odds market (lower is better). The market is the
  benchmark a Benter-style model has to beat; a model worse than the market has no edge. Also the
  market at the odds the prediction itself used: the model only ever sees those, so "model minus
  prediction-time market" is the model's own contribution and the rest is odds moving to the off.
- Only predictions made before post time count. A late package can make the scripts predict races
  that already ran; those saw the final odds and would flatter the model ("事後", listed as excluded).
- value: runners whose probability x the odds the prediction used was at least VALUE_LINE, bet 100
  yen each and paid at final odds.
- segments: ◎ results and log loss split by surface, distance band, field size and venue.
- misses: races the market saw and the model did not (the winner was a market favourite the model
  ranked low), and races where ◎ was a long shot that ran badly.
- health: per day, how many races had a package card, a prediction, past pages, odds and a result.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any, Iterable

from dashboard import data as D

VALUE_LINE = 1.2
PROB_BUCKETS = [(0.0, 0.05), (0.05, 0.10), (0.10, 0.20), (0.20, 0.35), (0.35, 1.01)]
EPS = 1e-6


def week_days(end: date) -> list[date]:
    """The seven days ending on `end` that have any race data."""
    available = set(D.available_days())
    return [d for d in (end - timedelta(days=i) for i in range(6, -1, -1)) if d in available]


def distance_band(distance: int | None) -> str:
    if not distance:
        return "不明"
    if distance <= 1400:
        return "短距離(〜1400)"
    if distance <= 1800:
        return "マイル(1500〜1800)"
    if distance <= 2200:
        return "中距離(1900〜2200)"
    return "長距離(2300〜)"


def field_band(n: int) -> str:
    if n <= 10:
        return "少頭数(〜10)"
    if n <= 14:
        return "中頭数(11〜14)"
    return "多頭数(15〜)"


@dataclass
class Settled:
    """One finished race with a prediction, reduced to what the review needs."""

    race: D.Race
    runners: list[D.Runner]  # finished runners that have a model probability
    model_p: dict[int, float]  # umaban -> model prob, renormalised over `runners`
    market_p: dict[int, float] | None  # umaban -> 1/odds normalised; None when odds are missing
    winner: int | None
    pred_market_p: dict[int, float] | None = None  # same, from the odds the prediction used


def result_complete(race: D.Race) -> bool:
    """Every runner still in the race has a result row. Right after a race netkeiba shows only the
    first five; counting those races would drop every ◎ that finished sixth or worse."""
    return race.finished and all(r.result is not None for r in race.active_runners)


def exclusion_reason(race: D.Race) -> str | None:
    """Why a race is left out of the score, or None when it counts."""
    if race.top is None:
        return "予想なし"
    if race.stage == D.AFTER_POST:
        return "発走後に作った予想"
    if race.top.cancelled:
        return "◎が取消・除外"
    if not race.finished:
        return "結果なし"
    if not result_complete(race):
        return "結果が上位だけ"
    if sum(1 for r in race.active_runners if r.prob is not None and r.result and r.result.rank) < 2:
        return "確率のある完走馬が2頭未満"
    return None


def _normalised_inverse(odds: dict[int, float | None], keys: list[int]) -> dict[int, float] | None:
    inv = {k: 1.0 / odds[k] for k in keys if odds.get(k)}
    if len(inv) != len(keys):
        return None
    total = sum(inv.values())
    return {k: v / total for k, v in inv.items()}


def settle(race: D.Race) -> Settled | None:
    if exclusion_reason(race) is not None:
        return None
    runners = [r for r in race.active_runners if r.prob is not None and r.result and r.result.rank]
    total = sum(r.prob for r in runners) or 1.0
    model_p = {r.umaban: r.prob / total for r in runners}
    keys = [r.umaban for r in runners]
    market_p = _normalised_inverse({r.umaban: r.result.odds for r in runners}, keys)
    pred_market_p = _normalised_inverse({r.umaban: r.pred_odds for r in runners}, keys)
    winner = next((r.umaban for r in runners if r.result.rank == 1), None)
    return Settled(race, runners, model_p, market_p, winner, pred_market_p)


@dataclass
class Tally:
    races: int = 0
    win: int = 0
    top3: int = 0
    stake: int = 0
    payout: float = 0.0
    model_ll: float = 0.0
    market_ll: float = 0.0
    ll_races: int = 0
    pred_model_ll: float = 0.0  # model LL over the races that also have prediction-time odds
    pred_market_ll: float = 0.0
    pred_ll_races: int = 0

    def add(self, s: Settled) -> None:
        top = s.race.top
        if top is None or top.result is None or top.result.rank is None:
            return
        self.races += 1
        self.stake += 100
        if top.result.rank == 1:
            self.win += 1
            self.payout += 100 * (top.result.odds or 0.0)
        if top.result.rank <= 3:
            self.top3 += 1
        if s.winner is not None and s.market_p is not None:
            self.model_ll += -math.log(max(s.model_p[s.winner], EPS))
            self.market_ll += -math.log(max(s.market_p[s.winner], EPS))
            self.ll_races += 1
        if s.winner is not None and s.pred_market_p is not None:
            self.pred_model_ll += -math.log(max(s.model_p[s.winner], EPS))
            self.pred_market_ll += -math.log(max(s.pred_market_p[s.winner], EPS))
            self.pred_ll_races += 1

    def as_dict(self) -> dict[str, Any]:
        return {
            "races": self.races,
            "win": self.win,
            "top3": self.top3,
            "win_rate": self.win / self.races if self.races else None,
            "top3_rate": self.top3 / self.races if self.races else None,
            "roi": self.payout / self.stake if self.stake else None,
            "model_logloss": self.model_ll / self.ll_races if self.ll_races else None,
            "market_logloss": self.market_ll / self.ll_races if self.ll_races else None,
            "logloss_races": self.ll_races,
            "pred_model_logloss": self.pred_model_ll / self.pred_ll_races if self.pred_ll_races else None,
            "pred_market_logloss": self.pred_market_ll / self.pred_ll_races if self.pred_ll_races else None,
            "pred_logloss_races": self.pred_ll_races,
        }


def calibration(settled: Iterable[Settled]) -> list[dict[str, Any]]:
    rows = []
    items = [(s.model_p[r.umaban], r.result.rank == 1) for s in settled for r in s.runners]
    for lo, hi in PROB_BUCKETS:
        inside = [(p, won) for p, won in items if lo <= p < hi]
        n = len(inside)
        rows.append({
            "bucket": f"{lo:.0%}–{min(hi, 1):.0%}",
            "runners": n,
            "mean_prob": sum(p for p, _ in inside) / n if n else None,
            "win_rate": sum(1 for _, w in inside if w) / n if n else None,
        })
    return rows


def value_bets(settled: Iterable[Settled]) -> dict[str, Any]:
    """Bets the AI could actually have made: probability x the odds the prediction saw. Judging by
    the final odds would pick runners the market drifted out after the prediction. Paid at the
    final odds (what a win ticket pays). Races whose predictions carry no odds are skipped."""
    bets = hits = 0
    payout = 0.0
    for s in settled:
        for r in s.runners:
            if r.prob is None or not r.pred_odds or r.prob * r.pred_odds < VALUE_LINE:
                continue
            bets += 1
            if r.result.rank == 1:
                hits += 1
                payout += 100 * (r.result.odds or 0.0)
    return {"line": VALUE_LINE, "bets": bets, "hits": hits, "roi": payout / (bets * 100) if bets else None}


def segments(settled: list[Settled]) -> dict[str, dict[str, dict[str, Any]]]:
    keys = {
        "surface": lambda s: s.race.surface or "不明",
        "distance": lambda s: distance_band(s.race.distance),
        "field": lambda s: field_band(len(s.race.active_runners)),
        "venue": lambda s: s.race.venue,
    }
    out: dict[str, dict[str, dict[str, Any]]] = {}
    for name, key in keys.items():
        tallies: dict[str, Tally] = {}
        for s in settled:
            tallies.setdefault(key(s), Tally()).add(s)
        out[name] = {k: t.as_dict() for k, t in sorted(tallies.items())}
    return out


def _runner_line(r: D.Runner) -> dict[str, Any]:
    return {
        "umaban": r.umaban,
        "name": r.name,
        "ai_rank": r.ai_rank,
        "prob": r.prob,
        "ninki": r.result.ninki if r.result else r.ninki,
        "odds": r.result.odds if r.result else r.odds,
        "rank": r.result.rank if r.result else None,
        "drivers": r.drivers[:4],
        "drags": r.drags[:4],
    }


def misses(settled: list[Settled]) -> dict[str, list[dict[str, Any]]]:
    market_saw: list[dict[str, Any]] = []
    overconfident: list[dict[str, Any]] = []
    for s in settled:
        winner = next((r for r in s.runners if r.result.rank == 1), None)
        top = s.race.top
        base = {"race_key": s.race.race_key, "race": f"{s.race.label} {s.race.name}".strip(), "day": s.race.race_key[:8]}
        if winner and winner.ai_rank and winner.ai_rank >= 6 and winner.result.ninki and winner.result.ninki <= 3:
            market_saw.append({**base, "winner": _runner_line(winner), "ai_top": _runner_line(top) if top else None})
        if top and top.result and top.result.rank and top.result.rank >= 8 and top.result.ninki and top.result.ninki >= 6:
            overconfident.append({**base, "ai_top": _runner_line(top), "winner": _runner_line(winner) if winner else None})
    return {"market_saw_model_missed": market_saw, "longshot_top_ran_badly": overconfident}


def health(day: D.Day) -> dict[str, Any]:
    races = day.races
    with_card = sum(1 for r in races if any(x.package_row for x in r.runners))
    stages: dict[str, int] = {}
    for r in races:
        stages[r.stage or "なし"] = stages.get(r.stage or "なし", 0) + 1
    no_result = [r.label for r in races if not r.finished]
    partial = [r.label for r in races if r.finished and not result_complete(r)]
    no_odds = [r.label for r in races if not any(x.odds_trail for x in r.runners)]
    # ◎ was a scratched horse: the race drops out of the score, and the pick was unusable.
    top_scratched = [
        f"{r.label}（{r.top.name}・{r.top.result.rank_text if r.top.result else '取消'}）"
        for r in races if r.top is not None and r.top.cancelled
    ]
    # Debut races have no past runs, but the past page still names sires.
    no_past = [r.label for r in races if not any(x.past_runs or x.sire for x in r.runners)]
    return {
        "races": len(races),
        "with_package_card": with_card,
        "prediction_stage": stages,
        "missing_result": no_result,
        "partial_result": partial,
        "top_scratched": top_scratched,
        "missing_odds": no_odds,
        "missing_past": no_past,
    }


@dataclass
class WeeklyReview:
    end: date
    days: list[date]
    per_day: dict[str, dict[str, Any]] = field(default_factory=dict)
    week: dict[str, Any] = field(default_factory=dict)
    calibration: list[dict[str, Any]] = field(default_factory=list)
    value: dict[str, Any] = field(default_factory=dict)
    segments: dict[str, Any] = field(default_factory=dict)
    misses: dict[str, Any] = field(default_factory=dict)
    health: dict[str, Any] = field(default_factory=dict)
    by_stage: dict[str, Any] = field(default_factory=dict)
    excluded: list[dict[str, str]] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "end": self.end.isoformat(),
            "days": [d.isoformat() for d in self.days],
            "per_day": self.per_day,
            "week": self.week,
            "calibration": self.calibration,
            "value": self.value,
            "segments": self.segments,
            "misses": self.misses,
            "health": self.health,
            "by_stage": self.by_stage,
            "excluded": self.excluded,
        }


def build_review(end: date, days: list[date] | None = None) -> WeeklyReview:
    days = week_days(end) if days is None else days
    review = WeeklyReview(end=end, days=days)
    all_settled: list[Settled] = []
    week = Tally()
    stages: dict[str, Tally] = {}
    for d in days:
        day = D.load_day(d)
        for race in day.races:
            reason = exclusion_reason(race)
            if reason:
                review.excluded.append({"day": d.isoformat(), "race": race.label, "reason": reason})
        settled = [s for s in (settle(r) for r in day.races) if s]
        tally = Tally()
        for s in settled:
            tally.add(s)
            week.add(s)
            stages.setdefault(s.race.stage or "なし", Tally()).add(s)
        all_settled.extend(settled)
        review.per_day[d.isoformat()] = tally.as_dict()
        review.health[d.isoformat()] = health(day)
    review.week = week.as_dict()
    review.by_stage = {k: t.as_dict() for k, t in sorted(stages.items())}
    review.calibration = calibration(all_settled)
    review.value = value_bets(all_settled)
    review.segments = segments(all_settled)
    review.misses = misses(all_settled)
    return review


# ---------------------------------------------------------------------------
# Markdown
# ---------------------------------------------------------------------------
def _p(v: Any, digits: int = 1) -> str:
    return "—" if v is None else f"{v * 100:.{digits}f}%"


def _f(v: Any, digits: int = 3) -> str:
    return "—" if v is None else f"{v:.{digits}f}"


def _tally_row(label: str, t: dict[str, Any]) -> str:
    return (
        f"| {label} | {t['races']} | {_p(t['win_rate'])} | {_p(t['top3_rate'])} | {_p(t['roi'], 0)} "
        f"| {_f(t['model_logloss'])} | {_f(t['market_logloss'])} |"
    )


TALLY_HEAD = "| | レース | ◎勝率 | ◎複勝率 | ◎単回収 | モデルLL | 市場LL |\n|---|---|---|---|---|---|---|"


def to_markdown(review: WeeklyReview) -> str:
    lines = [f"# 週次レビュー（〜{review.end.isoformat()}）", ""]
    if not review.days:
        return "\n".join(lines + ["この週はレースデータがありません。", ""])
    lines += ["## 成績（◎を単勝100円）", "", TALLY_HEAD]
    for d, t in review.per_day.items():
        lines.append(_tally_row(d, t))
    lines.append(_tally_row("**週計**", review.week))
    lines += ["", "LL = 勝ち馬に付けた確率の対数損失（低いほど良い）。モデルLL が市場LL を下回っていれば、最終オッズより当てている。", ""]
    if review.by_stage:
        lines += ["### 予想の段階別", "", TALLY_HEAD]
        lines += [_tally_row(k, t) for k, t in review.by_stage.items()]
        lines.append("")
    w = review.week
    if w.get("pred_logloss_races"):
        diff = w["pred_model_logloss"] - w["pred_market_logloss"]
        lines += [
            "### 予想時点のオッズとの比較",
            "",
            f"予想が使ったオッズの市場LL {_f(w['pred_market_logloss'])} に対して、モデルLL {_f(w['pred_model_logloss'])}"
            f"（{w['pred_logloss_races']}R、差 {diff:+.3f}）。マイナスならモデルの補正が市場に上乗せできている。"
            "最終オッズの市場LLとの差の残りは、予想後にオッズが動いた分。",
            "",
        ]

    lines += ["## 確率の較正", "", "| 予測確率 | 頭数 | 平均予測 | 実際の勝率 |", "|---|---|---|---|"]
    for c in review.calibration:
        lines.append(f"| {c['bucket']} | {c['runners']} | {_p(c['mean_prob'])} | {_p(c['win_rate'])} |")

    v = review.value
    lines += ["", f"## 妙味買い（確率×予想時点のオッズ ≥ {v['line']}、払戻は確定オッズ）", "", f"{v['bets']} 頭・的中 {v['hits']}・回収率 {_p(v['roi'], 0)}", ""]

    titles = {"surface": "芝ダ", "distance": "距離", "field": "頭数", "venue": "場"}
    lines += ["## 切り口別", ""]
    for name, rows in review.segments.items():
        lines += [f"### {titles.get(name, name)}", "", TALLY_HEAD]
        lines += [_tally_row(k, t) for k, t in rows.items()]
        lines.append("")

    def runner_text(r: dict[str, Any] | None) -> str:
        if not r:
            return "—"
        bits = f"{r['umaban']} {r['name']}（AI{r['ai_rank']}位 {_p(r['prob'])}・{r['ninki']}人気 {r['odds']}倍・{r['rank']}着）"
        if r["drivers"] or r["drags"]:
            bits += f" ＋{'/'.join(r['drivers'])} −{'/'.join(r['drags'])}"
        return bits

    m = review.misses
    lines += ["## 見逃し：市場は評価、モデルは低評価だった勝ち馬", ""]
    lines += [f"- {x['day']} {x['race']}: 勝ち {runner_text(x['winner'])} / ◎ {runner_text(x['ai_top'])}" for x in m["market_saw_model_missed"]] or ["- なし"]
    lines += ["", "## 過信：人気薄の◎が大敗", ""]
    lines += [f"- {x['day']} {x['race']}: ◎ {runner_text(x['ai_top'])} / 勝ち {runner_text(x['winner'])}" for x in m["longshot_top_ran_badly"]] or ["- なし"]

    lines += ["", "## 集計から外したレース", ""]
    by_reason: dict[str, dict[str, list[str]]] = {}
    for x in review.excluded:
        by_reason.setdefault(x["reason"], {}).setdefault(x["day"][5:], []).append(x["race"])
    for reason, days_ in by_reason.items():
        parts = [f"{d} {len(rs)}R" if len(rs) > 6 else f"{d} {', '.join(rs)}" for d, rs in days_.items()]
        lines.append(f"- {reason}（{sum(len(rs) for rs in days_.values())}R）: {' / '.join(parts)}")
    if not by_reason:
        lines.append("- なし")

    lines += ["", "## データの欠け", ""]
    for d, h in review.health.items():
        stage = "・".join(f"{k}{n}" for k, n in h["prediction_stage"].items())
        lines.append(f"- {d}: {h['races']}R（パッケージ {h['with_package_card']}・予想 {stage}）")
        for key, label in (("missing_result", "結果なし"), ("partial_result", "結果が上位だけ（集計から除外）"), ("top_scratched", "◎が取消・除外（集計から除外）"), ("missing_odds", "オッズなし"), ("missing_past", "馬柱なし")):
            if h[key]:
                lines.append(f"  - {label}: {', '.join(h[key])}")
    lines.append("")
    return "\n".join(lines)
