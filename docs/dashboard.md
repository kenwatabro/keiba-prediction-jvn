# 競馬AIダッシュボード(src/dashboard)

2026-12-12、ユーザー依頼。「レースごとに展開予想、馬と騎手の調子やステータスがダビスタ・ウイポ・ウマ娘みたいに見られて、
AI の予想印も見られる、見ていて面白いダッシュボードを Tailscale からいつでも」。
構成は `~/projects/market_monitoring_revise` の `mm.web`(docs/dashboard.md)にならい、FastAPI + Jinja を 127.0.0.1 で待たせて
Tailscale の `serve` で自分の tailnet にだけ公開する(Funnel は使わない)。

## 方針
- **ファイルを読むだけ。** 予測・収集・比較のジョブが書いたファイルをそのまま出す。DB もモデルも持たない。
- 新しく計算するのは表示のための 3 つだけで、どれも純関数に単体テスト(`tests/test_dashboard.py`)。
  - ランク(`ranks.py`): パッケージの列をその日の出走馬の中で並べた百分位を S〜F に。
  - 調子(`ranks.py`): SpeedFigTrend の百分位を 絶好調〜絶不調 の 5 段階に。2 走未満は「未知」。
  - 展開(`pace.py`): netkeiba の過去 5 走ページの最初のコーナーの位置と脚質の表示から隊列とペース(ハイ・ミドル・スロー)。モデルには入れない。
- 架空の数字は出さない。分からない値は `—`、測れないランクは `?`。

## データの流れ
| 画面の要素 | もと | 書くジョブ |
|---|---|---|
| 出馬表・過去の成績の集計(ランクの材料) | `data/packages/*/prediction_base_weekend.csv` | 金曜のパッケージ(ワークステーション) |
| AI 予想(朝の暫定) | `data/raceday/YYYYMMDD/preview/predictions_YYYYMMDD.csv` | `jra-ai-preview.timer`(土日 08:10、全レース、馬体重なし、Discord なし) |
| AI 予想(直前) | `data/raceday/YYYYMMDD/output/predictions_YYYYMMDD_<RaceKey>.csv` | `jra-raceday-runner`(馬体重の発表後、Discord と同じもの) |
| 過去 5 走・脚質・血統 | `data/netkeiba_archive/YYYYMMDD/<race_id>/past_m720_*.html` | `jra-netkeiba-collector`(08:30 の起動時に全レース 1 回) |
| 馬体重・取消・騎手名 | 同 `shutuba_*.html` | 同(発走 60・30・10 分前) |
| 単勝オッズとその推移 | 同 `odds_t1_*.json` | 同(60・30・15・5・2 分前と確定) |
| 着順・タイム・通過 | 同 `result_*.html` | 同(発走 10 分後から) |

パッケージがない日(VAN 解約後)も netkeiba のページだけでレースと出走馬は出る(ランクと AI 予想は出ない)。

## 画面
| 画面 | URL | 中身 |
|---|---|---|
| レース | `/`、`/?d=YYYY-MM-DD` | その日の成績(◎の勝率・複勝率・単勝回収率)、次のレース、競馬場ごとのレースの札(◎の馬・ペース・状態・結果) |
| レース詳細 | `/race/<RaceKey>` | 展開予想(隊列の図とペース)、AI 予想の表(勝率・単勝・妙味・着順)、出走馬のステータスカード(ランク 7 項目・調子・脚質・近走・血統・AI の評価の理由)、結果 |
| 騎手 | `/jockeys` | 今日の騎乗数・勝ち・複勝圏・AI の見込み勝利数・腕前のランク・騎乗の一覧 |
| 成績 | `/history` | 日ごとの AI◎ の成績(netkeiba の結果を集め始めた 2026-12-12 以降) |
| 見かた | `/guide` | ランク・調子・展開・妙味の決め方 |

日付を指定しないときは、今日以降でいちばん近い開催日(なければ最新の日)を出す。

## 起動
```bash
venv/bin/pip install -r requirements-dashboard.txt   # 初回だけ
venv/bin/uvicorn dashboard.app:app --app-dir src --host 127.0.0.1 --port 8772   # 手で起動
systemctl --user enable --now jra-keiba-dashboard.service jra-ai-preview.timer   # 常駐と朝の暫定予想
# Tailscale(443・8443-8445・10000 はほかのアプリが使用中。Funnel は使わない = tailnet だけ)
sudo tailscale serve --bg --https=10001 http://127.0.0.1:8772
tailscale serve status
```
iPhone は Safari で `https://<PC名>.<tailnet>.ts.net:10001/` → 共有 →「ホーム画面に追加」。

## 振り返り（内省ループ）

毎週月曜 6:00 に `jra-weekly-review.timer` が前の週（〜日曜）を振り返り、ダッシュボードの「振り返り」タブに出す。Discord には送らない。

1. `scripts/review/weekly_review.py`: 予想と netkeiba の確定結果を突き合わせて `data/reviews/<日曜>/review.md`・`review.json` を書く（機械的な集計）。◎の成績、モデルと最終オッズ市場の対数損失、確率の較正、妙味買い、芝ダ・距離・頭数・場ごとの成績、見逃しと過信、データの欠けが入る。全頭の着順がそろったレースだけを数える。
2. `scripts/review/introspect.py`: `claude -p` に読み取り専用ツール（Read/Grep/Glob）だけを渡し、レビューから気づき・仮説と検証案・運用の問題・教訓候補を `introspection.md` に書かせる。ファイルの変更、コマンド実行、マージ、デプロイはしない。
3. 人が「教訓候補」から採用したものを `data/reviews/lessons.md` に書き足す。次の週の内省はこれを読んで、それに反する提案をしない。仮説の検証と取り込みは月次の再学習で行う。

netkeiba は発走直後、払戻と上位 5 頭だけの速報ページを出す。収集は全頭の着順が出るまで 10 分おきに取り直す（3 時間で打ち切り）。それ以前に保存した速報版は `scripts/mini_raceday/backfill_results.py YYYYMMDD ...` で取り直せる。

## JRA 各馬ラップタイム

2026年のジャパンカップから、JRA は GI の翌日に各馬の区間ラップ（トラッキング由来の参考値）を
PDF で公開している（https://www.jra.go.jp/datafile/seiseki/laptime/）。PDF は画像だけで文字がないため、
`scripts/jra_laptime/fetch_laptime.py` が新しい PDF を `data/jra_laptime/raw/` に落とし、
`claude -p`（Read のみ）に表を読ませて `data/jra_laptime/<race_id>.json` と `laps.csv` を作る。
ラップの合計＝走破タイム、先頭3つ＝前半3F、最後の3つ・2つ＝上がり3F・2F の照合が合わない読み取りは捨てて
1回だけやり直し、それでも駄目なら `failed.json` に残す。毎日 21:00 に `jra-laptime.timer` が回す（通知なし）。
JRA は素の Python の User-Agent には 403 を返すので UA は `Mozilla/5.0`。

## 調教（競馬ブック、手入力）

`data/keibabook_chokyo/*.md` に置いた調教メモを、出走馬カードに「調教」行として表示する。
1ファイル = 1日1場。先頭行は `# 競馬ブック調教データ YYYY-MM-DD 場名`、レースごとに `## NR ...`、
各馬は `- 馬名「短評」→ 12/23栗CW良 馬なり余力 85.4-69.7-54.5-38.6-12.0 [8]` の形（矢印は ↗ → ↘）。
馬名の空白を除いて出馬表と突き合わせる。同じ日・場のファイルが複数あれば、名前順で後のものが優先。
連闘などで「（前回）のみ」の馬は「前回分」と表示する。パーサは `src/keibabook/chokyo.py`。
