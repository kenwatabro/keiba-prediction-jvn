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
