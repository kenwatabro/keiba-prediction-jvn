# JRA-VAN 解約に向けた特徴量インベントリ（v5 / 144 特徴量）

作成: 2026-12-22 / 対象モデル: `weekend_20261219` パッケージ（`v5_direct_residual_live_2026-12-06`、契約 `race_day_weight`）

この文書の目的は二つ。v5 が使う 144 特徴量のそれぞれについて、netkeiba の無料ページだけで作れるか、解約前に JV DB から一度シードしておく必要があるか、プレミアム会員が要るか、あきらめるしかないかを整理すること。もう一つは、解約前にやっておく作業を洗い出すこと。

---

## 0. 前提と注意（最初に読む）

| 項目 | 内容 |
|---|---|
| 特徴量リスト | `data/packages/weekend_20261219/model.features.json` の `feature_columns`（144）。`v5_base_pl.features.json` と `v5_direct_residual_s2.features.json` も同じ 144 列で、追加の特徴量は無い |
| **v5 拡張特徴量の計算コードはこのマシンに無い** | ClassLevel、前走市場、上がり、SpeedFig、Elo、展開（Prior*/Field*）、HCRel/WCRel の計 **約 70 列** は、ワークステーション側リポジトリ `/home/k/projects/jra-van`（`scripts/workstation_ml/build_nightly_v5_package.py`、branch `feature/accuracy-fix-2026-10`、commit `acaf50d`、dirty）で作られている（manifest.json の `command` 欄より）。このリポジトリにも本番チェックアウトにも実装は無く、あるのは `src/model/feature_registry.py` の表示名だけ。**下の表のうちこの約 70 列の定義は、列名・表示名・`prediction_base_weekend.csv` の値分布からの推定**で、該当行には「推定」と書いた |
| 基本特徴量（約 74 列） | `src/preprocessing/make_dataset.py`（`build_feature_frame` → `_add_historical_features`、`_add_recent_form_features`）で計算されている。使うのは **RA と SE だけ**（UM・KS・CH は使っていない。KeiroCD・HinsyuCD も SE から取っている） |
| レース当日の上書き | `scripts/mini_raceday/predict_today_netkeiba_weights.py` が netkeiba の出馬表から BaTaijyu・ZogenSa（`merge_weights`）と取消を、オッズ API から市場確率を取り、パッケージの値を上書きしている。他の 140 列はパッケージの値をそのまま使う |
| 確認できた netkeiba ページ | `data/netkeiba_archive/2026121*–2026122*/<race_id>/` 配下の `shutuba_*.html`、`past_*.html`、`result_*.html`、`odds_t1_*.json`。**db.netkeiba.com の馬・騎手・レースのページと、調教ページ（oikiri / training）は保存されていない**ので未検証。そうした箇所には「未検証」と書いた |
| 重要度 | パッケージ内のモデルから LightGBM の gain 重要度（全体に占める%）を算出した。**resid** = `model.txt`（実際に配信している市場残差モデル）、**base** = `v5_base_pl.txt`。リポジトリ内に ablation（特徴量を除いた再学習）の結果は**見つからなかった** |

### 記号

| 判定 | 意味 |
|---|---|
| **A** | netkeiba の無料ページだけで作れる（出馬表・5走表・結果・オッズ） |
| **A+** | 無料で作れるが、過去レースの結果ページを追加で取るか、アーカイブが溜まるのを待つ必要がある |
| **B** | 長い履歴が必要。解約前に JV DB からシードし、その後は netkeiba の結果ページで差分更新する |
| **B/db** | B のほか、db.netkeiba.com の馬ページ（全戦績）で代わりがきく可能性がある（未検証） |
| **C** | netkeiba プレミアムが必要（調教） |
| **D** | そのままの再現は不可能。近似で置き換えるか、捨てる |

---

## 1. netkeiba の各ページで実際に取れる項目（保存ページで確認）

| ページ | URL | 無料 | 確認できた項目 | 取れないもの |
|---|---|---|---|---|
| 出馬表 | `race/shutuba.html` | ○ | 開催・回・日・R、発走時刻、芝ダ・距離・回り・内外・コース区分、条件・重量種別・頭数・本賞金（1〜5着）、グレードアイコン。馬ごとに枠・馬番・馬 ID（＝KettoNum）・性齢・斤量・騎手コード・見習記号・調教師コード・東西・馬体重(増減)・取消。**`compare_netkeiba_card.py` による JV 突合は 12/13 の 492 行でほぼ 100% 一致**（ただし HassoTime は 10% が 1 分ずれる。例: 1510→1511） | 馬主、毛色、品種、ブリンカー |
| 5走表 | `race/shutuba_past.html` | ○（`past.py` の docstring と保存ページで確認。新馬戦は 0 走、古馬は最大 5 走が全頭分取れている） | 馬ごとに父・母・母父、**性齢＋毛色（例「セ5栗」）**、斤量、間隔（中○週）、休養明け成績、脚質ラベル（逃/先/差/追）、調教師。過去走ごとに日付・場・R、レース名とクラス（OP/GIII など）、芝ダ距離・走破タイム・馬場、頭数・馬番・**人気**・騎手・斤量、**通過順**、**上がり 3F**、馬体重(増減)、勝ち馬と**着差秒**（勝った走では 2 着との差がマイナスで入る）、db レース ID のリンク | **過去走の単勝オッズ**、上がり順位、賞金、地方・海外の区別（場名で判定する必要あり） |
| 結果 | `race/result.html` | ○ | 着順・枠・馬番・馬 ID・性齢・斤量・騎手（コードはリンク）・タイム・着差・人気・**単勝オッズ**・後 3F・厩舎（コードはリンク）・馬体重。ラップ（200m ごと）・ペース・コーナーごとの通過順位・払戻 | 馬主・賞金の列（本賞金は RaceData02 から着順で割り当てる）。表の「コーナー通過順」列は保存ページでは空欄で、別セクション「コーナー通過順位」に載っている |
| 単勝オッズ API | `api/api_get_jra_odds.html` | ○ | `action=init` は約 1 時間前の値（15:15 に取得しても official 14:15）、`action=update` は最新値（15:14:48）。ページの文言は「無料版: 1時間に1回の定期更新＋1日5回まで手動更新」 | 匿名での `update` がいつまで使えるかは不明 |
| db 馬ページ | `db.netkeiba.com/horse/<id>` | 一般には無料とされる（**未検証**） | 全戦績（日付・場・R・頭数・枠・馬番・オッズ・人気・着順・騎手・斤量・距離・馬場・タイム・着差・通過・上がり・馬体重・賞金）、馬主、生産者、毛色。タイム指数などは有料とされる | 2024 年以降、戦績表が AJAX 読み込みになった可能性があり、要確認 |
| db レースページ | `db.netkeiba.com/race/<id>` | 一般には無料とされる（**未検証**） | 結果に加えて調教師・**馬主**・賞金（万円）の列 | タイム指数・調教タイム・厩舎コメントの列は有料とされる |
| 調教（追切） | `race/oikiri.html`、`db.netkeiba.com/horse/training.html?id=` | **ほぼ確実に一部有料（未検証）** | 5走表・出馬表にはリンクしかなく、中身は保存されていない。一般的な理解では、無料は評価ランクや短評の一部だけで、**調教タイム（4F・ラップ）はプレミアム**。保存ページで確認できたプレミアム要素は、オッズのリアルタイム更新・厩舎コメント全文・タイム指数（speed.html、「タイム指数マスター」）・ポジションマップ・相性度 | **プレミアムでも、出走馬の最終追切程度しか出ない可能性が高い**。JV の HC/WC のように、全馬の全時計（母集団）が出るとは考えにくい |

---

## 2. 特徴量インベントリ

列の意味は次のとおり。計算箇所の `MD` は `src/preprocessing/make_dataset.py`、`WS` はワークステーション側 jra-van リポジトリ（このマシンに無い）。JV 依存はレコード種別と項目名。gain は resid / base（%）。

### G1 レース条件（19 列）— 判定 A

| 特徴量 | 計算箇所 | JV 依存 | 履歴 | netkeiba の供給元 | 判定 | gain |
|---|---|---|---|---|---|---|
| JyoCD, Kaiji, Nichiji, RaceNum | MD（RA キー） | RA | 不要 | 出馬表（race_id と RaceData02） | A | 1.65/0.71 ほか ≤0.2 |
| YoubiCD | MD | RA | 不要 | 開催日から計算（`shutuba.py`） | A | 0.10/0.03 |
| GradeCD | MD | RA.GradeCD | 不要 | 出馬表のグレードアイコン、名前付きレースは E | A | 0.08/0.07 |
| JyuryoCD, JyokenCD1–5 | MD | RA | 不要 | 出馬表 RaceData02（`parse_conditions`） | A | JyokenCD2 0.48/0.30、他は小さい |
| Kyori, DistanceBucket, TrackCD, CourseKubunCD | MD（`_bucket_distance`） | RA | 不要 | 出馬表 RaceData01（`parse_track`） | A | TrackCD 0.98/0.41 |
| HassoTime | MD | RA.HassoTime | 不要 | 出馬表「HH:MM発走」 | A（**1 分ずれを要調査**） | 0.30/0.37 |
| TorokuTosu | MD | RA.TorokuTosu | 不要 | 出馬表「NN頭」 | A | 0.14/0.13 |
| ClassLevel | WS（推定） | RA.JyokenCD5＋GradeCD | 不要 | 出馬表（JyokenCD5 と GradeCD） | A | 0.02/0.22 |

> 気づいた点: パッケージ内では、2勝クラスや1勝クラスでも名前付き特別戦（GradeCD=E）だと ClassLevel=4.5 になり、3勝クラスの平場より高い値になっている。実装の意図を確認したほうがよい。netkeiba 側も同じ E 判定をしているので、再現はできる。

### G2 馬・騎手の条件（10 列）— 判定 A

| 特徴量 | 計算箇所 | JV 依存 | 履歴 | netkeiba の供給元 | 判定 | gain |
|---|---|---|---|---|---|---|
| Wakuban, Umaban, SexCD, Barei, Futan, TozaiCD, MinaraiCD, UmaKigoCD | MD | SE | 不要 | 出馬表（突合で約 100% 一致） | A | Umaban 0.76、Futan 0.76、Barei 0.85 |
| KeiroCD（毛色） | MD | SE.KeiroCD | 不要 | **5走表の「セ5栗」**（出馬表には無い）、db 馬ページ | A | 0.89/0.17 |
| HinsyuCD | MD | SE.HinsyuCD | 不要 | 現行 JRA では常に 1（サラ系）。パッケージ内も全行 1 なので定数でよい | A | 0.00 |

### G3 当日の馬体重（2 列）— 判定 A（現在も netkeiba で上書き済み）

| 特徴量 | 計算箇所 | JV 依存 | 履歴 | netkeiba の供給元 | 判定 | gain |
|---|---|---|---|---|---|---|
| BaTaijyu, ZogenSa | MD（SE）→当日は `merge_weights` | SE（当日は WH） | 不要 | 出馬表の Weight。新馬の ZogenSa は NaN にする処理あり | A | 2.85/1.25、0.89/0.35 |

### G4 馬の通算成績（6 列）— 判定 B/db

| 特徴量 | 計算箇所 | JV 依存 | 履歴 | netkeiba の供給元 | 判定 | gain |
|---|---|---|---|---|---|---|
| HorseStartsBefore, HorseWinRateBefore, HorseTop3RateBefore, HorseAvgFinishBefore, HorseAvgFinishPctBefore | MD `_build_rate_history` | SE.KakuteiJyuni, KettoNum、RA.SyussoTosu | **データ開始（2014-01-01）からの全戦績** | db 馬ページの全戦績（未検証）、またはシード＋結果ページで差分更新 | B/db | 合計 3.5/3.7 |
| PrizePerStartBefore | WS（推定） | SE.Honsyokin（または RA.Honsyokin1–5 と着順） | 全戦績 | 結果ページ RaceData02 の本賞金を着順で割り当てる（同着・降着に注意）。db 馬ページの賞金列 | B/db | 1.05/1.80 |

注: JV のデータには JRA のレースしか無い。netkeiba の戦績には地方・海外の走も混ざるので、**JRA の場（JyoCD 01–10）に絞らないと学習時と分布がずれる**。

### G5 馬の近走（15 列）— 判定 A（5走表）

| 特徴量 | 計算箇所 | JV 依存 | 履歴 | netkeiba の供給元 | 判定 | gain |
|---|---|---|---|---|---|---|
| HorseDaysSinceLastRace, HorseDistanceChange | MD（`horse_daily`） | SE＋RA.Kyori | 前走 | 5走表の日付・距離 | A | **3.12/1.17**、1.31/0.84 |
| HorseLast3Starts, Last3WinRate, Last3Top3Rate, Last3AvgFinish, Last3BestFinish, Last3FinishStd, Last3Top3Count, Last3AvgFinishPct | MD `_add_recent_form_features` | SE.KakuteiJyuni、RA.SyussoTosu | 直近 3 出走日 | 5走表の着順・頭数 | A | 合計 5.6/2.2 |
| HorseLast1Finish, HorseLast1FinishPct, HorseLast1ToLast3Gap | 同上 | 同上 | 前走 | 5走表 | A | 0.55/**3.26**、0.65/**5.01** |
| PrevClassLevel, ClassLevelChange | WS（推定） | 前走の RA.JyokenCD・GradeCD | 前走 | 5走表 Data02 のクラス表記（OP/GIII/1勝 など）。厳密には前走の出馬表・結果ページ | A | 0.20/0.46、0.13/1.44 |

再現上の注意: JV では取消・除外の馬も SE に行が残り、着順 0・出走数 0 として「3 行の窓」に数えられる。5走表にも取消・除外の行は出る（`finish=None`）ので、同じ扱いにする必要がある。地方・海外の走は除外する。

### G6 前走の市場評価（6 列）— 判定 A+（base で最大の特徴量群）

| 特徴量 | 計算箇所 | JV 依存 | 履歴 | netkeiba の供給元 | 判定 | gain |
|---|---|---|---|---|---|---|
| PrevNinki, PrevNinkiPct, Last3MeanNinki | WS（推定） | 過去 SE.Ninki と SyussoTosu | 直近 3 走 | 5走表の人気・頭数 | A | 0.24/0.78、0.62/**5.43**、0.57/0.63 |
| PrevLogOdds, PrevImpliedProb, Last3MeanLogOdds | WS（推定） | 過去 SE.Odds（確定単勝） | 直近 3 走 | **5走表にはオッズが無い**。前走レースの結果ページ（無料、race_id は 5走表のリンクから取れる）か、db 馬ページ、またはアーカイブ（collector が全レースの結果と `odds_t1_final` を保存している） | A+ | 0.60/**7.61**、0.42/**7.25**、1.40/4.68 |

### G7 前走のタイム・上がり（6 列）— 判定 A / A+

| 特徴量 | 計算箇所 | JV 依存 | 履歴 | netkeiba の供給元 | 判定 | gain |
|---|---|---|---|---|---|---|
| PrevTimeDiff, Last3MeanTimeDiff | WS（推定） | SE.TimeDiff（勝ち馬はマイナス） | 直近 3 走 | 5走表 Data07「(0.3)」、勝った走は「(-0.1)」 | A | 1.55/2.05、1.09/0.66 |
| PrevHaronL3, Last3MeanHaronL3 | WS（推定） | SE.HaronTimeL3 | 直近 3 走 | 5走表 Data06「(32.2)」 | A | 1.65/1.13、1.31/0.95 |
| PrevHaronL3Rank, Last3MeanHaronL3Rank | WS（推定） | 前走の全馬 SE.HaronTimeL3 | 直近 3 走（全出走馬分） | 前走の結果ページで全馬の後 3F を取って順位を出す | A+ | 0.56/0.52、0.96/0.40 |

### G8 スピード指数（7 列）— 判定 B（resid で最大級の特徴量群）

| 特徴量 | 計算箇所 | JV 依存 | 履歴 | netkeiba の供給元 | 判定 | gain |
|---|---|---|---|---|---|---|
| PrevSpeedFig, Last3MeanSpeedFig, Last3MaxSpeedFig, SpeedFigTrend | WS（推定。基準タイムと馬場差で補正した指数とみられる） | SE.Time、RA.Kyori・TrackCD・SibaBabaCD/DirtBabaCD（斤量補正があるなら SE.Futan も） | **基準タイム表には数年分の全レース**、馬場差には**その日の全レース** | 走破タイム・馬場は結果ページと 5走表から取れる（無料）。基準タイム表は JV 履歴で作ったものを持ち越す | B | **2.24/1.92、2.57/1.14、2.59/1.11**、1.33/0.69 |
| BestSpeedFigBefore, BestSpeedFigDistanceBefore, DistFromBestSpeedFigDistance | WS（推定） | 同上 | **生涯全走** | シードの後、差分更新 | B | **3.44**/0.82、0.52/0.38、0.47/0.30 |

### G9 Elo レーティング（6 列）— 判定 B

| 特徴量 | 計算箇所 | JV 依存 | 履歴 | netkeiba の供給元 | 判定 | gain |
|---|---|---|---|---|---|---|
| HorseElo, HorseEloSurface, HorseEloGainLast3 | WS（推定。初出走は 1500） | SE.KakuteiJyuni（全出走馬）、RA.TrackCD | **2014 年以降の全 JRA レースを時系列順に**（相手のレートに依存するので、個別の馬ページでは作れない） | 解約時点のレート状態をシードし、以後は結果ページ（全レース）の着順で更新 | B | 0.63/0.33、1.18/1.45、0.66/**2.96** |
| HorseEloRankInField, HorseEloDiffFromFieldMax, HorseEloFieldMean | WS（推定） | 当日の出走馬の Elo | 同上 | 出馬表の出走馬リストから計算 | B | 0.43/0.56、0.77/0.54、0.43/1.07 |

### G10 馬の条件別成績（12 列）— 判定 B/db

| 特徴量 | 計算箇所 | JV 依存 | 履歴 | netkeiba の供給元 | 判定 | gain |
|---|---|---|---|---|---|---|
| HorseSameVenue{Starts,WinRate,Top3Rate}Before | MD `_build_context_rate_history`（馬×JyoCD） | SE、RA | 全戦績 | db 馬ページ、またはシード | B/db | 0.94/0.10 ほか |
| HorseSameDistance{…}Before | 同上（馬×Kyori） | SE、RA | 全戦績 | 同上 | B/db | Top3 1.55/0.17 |
| HorseDistanceBucket{…}Before | 同上（馬×DistanceBucket） | SE、RA | 全戦績 | 同上 | B/db | 0.90/0.26 ほか |
| HorseJockey{…}Before | 同上（馬×KisyuCode） | SE.KisyuCode | 全戦績 | db 馬ページの騎手名（コードに対応付けが要る）、またはシード | B/db | 0.47/0.12 ほか |

### G11 騎手（14 列）— 判定 B

| 特徴量 | 計算箇所 | JV 依存 | 履歴 | netkeiba の供給元 | 判定 | gain |
|---|---|---|---|---|---|---|
| Jockey{Starts,WinRate,Top3Rate}Before、Jockey{WinRate,Top3Rate}SmoothBefore（全体平均を事前分布にし、重み 20 で縮約） | MD `_build_rate_history` / `_build_smoothed_rate_history` | SE.KisyuCode・KakuteiJyuni | **2014-01-01 からの累積**（窓なし） | 結果ページの騎手コードで差分更新（コードは JV と一致することを突合で確認済み）。db 騎手ページの年度別成績で近似もできるが、分布がずれる | B | 合計 2.3/4.0 |
| JockeyVenue / JockeySameDistance / JockeyDistanceBucket ×{Starts,Win,Top3} | MD（騎手×場、×距離、×距離帯） | 同上＋RA | 同上 | シード＋差分更新のみ（無料ページに場別・距離別の累積は無い） | B | JockeyVenueTop3 0.78/**1.52** ほか |

### G12 調教師（11 列）— 判定 B

| 特徴量 | 計算箇所 | JV 依存 | 履歴 | netkeiba の供給元 | 判定 | gain |
|---|---|---|---|---|---|---|
| Trainer{Starts,WinRate,Top3Rate}Before、Trainer{…}SmoothBefore | MD | SE.ChokyosiCode | 2014 年からの累積 | 結果ページの厩舎リンクにあるコード（一致を確認済み） | B | 合計 3.0/2.4 |
| TrainerDistanceBucket ×3、TrainerJockey ×3 | MD | SE＋RA | 同上 | シード＋差分更新 | B | 合計 4.1/2.7 |

### G13 馬主（3 列）— 判定 B（＋対応付けのリスクあり。落とす候補）

| 特徴量 | 計算箇所 | JV 依存 | 履歴 | netkeiba の供給元 | 判定 | gain |
|---|---|---|---|---|---|---|
| OwnerStartsBefore, OwnerWinRateSmoothBefore, OwnerTop3RateSmoothBefore | MD `_build_smoothed_rate_history`（BanusiCode） | SE.BanusiCode | 2014 年からの累積 | **出馬表・結果ページ（race.netkeiba）には馬主が無い**。db レースページか db 馬ページ（未検証）で取得する。netkeiba の馬主 ID と JV の BanusiCode が一致するかは**未確認**なので、名前で対応付ける（BN マスタか SE の馬主名が要る） | B（対応付けに失敗したら D） | 1.39/0.58、1.03/0.64、1.12/0.81（**合計 3.5/2.0**） |

### G14 展開（11 列）— 判定 A（一部 B/db）

| 特徴量 | 計算箇所 | JV 依存 | 履歴 | netkeiba の供給元 | 判定 | gain |
|---|---|---|---|---|---|---|
| PriorEarlyPosPct, PriorLast3MeanEarlyPosPct, PriorLast3FrontRate | WS（推定: 最初のコーナーの位置 ÷ 頭数） | SE.Jyuni1c–4c、RA.SyussoTosu | 直近 3 走 | 5走表 Data06 の通過順と頭数（`PastRun.first_corner_pct` がほぼ同じ計算） | A | 0.76/0.46、**1.56**/0.60、0.11/0.16 |
| PriorFrontRunnerRate | WS（推定: 通算の先行率） | 同上 | 全戦績の可能性あり | 5走表で近似するか、シード／db 馬ページ | B/db（5走で近似すれば A） | 0.85/0.49 |
| PriorIsFrontCandidate, FieldFrontRunnerCount, FieldFrontRunnerRatio, FieldOtherFrontCount, FieldLoneFrontFlag, FieldPacePressure, PaceAdvantageScore | WS（推定。出走馬全体で集計） | 上の値 | 当日の出走馬 | 出馬表と 5走表から計算 | A | PaceAdvantageScore 1.22/0.67、他は小さい |

注: PriorEarlyPosPct は 552 行中 304 行しか値が無い（新馬や、1 コーナーの通過順が無い短距離戦などが欠損とみられる）。この欠損の出方まで合わせる必要がある。

### G15 調教（16 列）— 判定 C（厳密な再現は D）

| 特徴量 | 計算箇所 | JV 依存 | 履歴 | netkeiba の供給元 | 判定 | gain |
|---|---|---|---|---|---|---|
| HCRel_DaysAgo, HCRel_Count14d | WS（推定。MD `_merge_workout_features` の発展形） | **HC**（坂路）: ChokyoDate, ChokyoTime, KettoNum, TresenKubun | 直近 14 日。DaysAgo は上限なしで最大 1848 日 | 調教ページ（プレミアム、未検証）。Count14d は平均 5.1 本で、**全ての時計を数えている**。netkeiba の追切ページは最終追切が中心で、本数まで出るか不明 | C | 1.25/0.31、**2.11**/0.38 |
| HCRel_Time4Z, HCRel_Lap1Z | WS（推定: 同じ日・同じトレセンの全馬の時計で標準化） | HC.HaronTime4, LapTime1 | **母集団（出走予定のない馬も含む全馬）の当日分** | netkeiba は出走馬の分しか出ない。出走馬の中での Z 値で近似するしかない | **D**（近似すれば C） | 0.78/0.56、1.09/0.77 |
| HCRel_Accel1F | WS（推定: 終い 2F と終い 1F の差） | HC.HaronTime2, LapTime1（LapTime2） | 最終追切 | 調教ページ（プレミアム）のラップ | C | **1.97**/0.53 |
| HCRel_Time4SelfDiff, HCRel_Lap1SelfDiff | WS（推定: その馬の過去の時計との差） | HC | **その馬の全調教履歴** | db の調教履歴ページ（プレミアム、未検証）＋HC のシード | C＋B | 0.84/0.45、0.73/0.49 |
| HCRel_FastCount14d | WS（推定: 閾値より速い本数） | HC | 14 日＋閾値を決める母集団 | 近似のみ | C/D | 0.56/0.11 |
| WCRel_*（上と同じ 8 種） | 同上 | **WC**（ウッド）: Course, BabaAround, HaronTime5/4/3, LapTime1 | 同上 | 同上 | C / D | 合計 3.5/2.0（Lap1Z 1.19 が最大） |

HC と WC の合計 gain は **resid 12.8% / base 5.6%**（HC 9.3/3.6、WC 3.5/2.0）。resid モデルの上位 10 特徴量のうち 2 つ（HCRel_Count14d が 7 位、HCRel_Accel1F が 8 位）が調教。

---

## 3. 結論

### (a) netkeiba の無料ページだけで作れる（69 列）

| 特徴量群 | 列数 | 取得元 | gain resid/base |
|---|---|---|---|
| G1 レース条件、G2 馬の条件、G3 馬体重 | 31 | 出馬表（突合済み）、5走表（毛色） | 約 13/7 |
| G5 近走 | 15 | 5走表 | 約 12/15 |
| G6 前走人気 3 列 | 3 | 5走表 | 1.4/6.8 |
| G6 前走オッズ 3 列、G7 上がり順位 2 列 | 5 | 前走の結果ページ（無料で追加取得）か、アーカイブの蓄積（A+） | 3.9/20.5 |
| G7 着差・上がり 4 列 | 4 | 5走表 | 5.6/4.8 |
| G14 展開（PriorFrontRunnerRate を 5 走で近似する場合を含む） | 11 | 5走表＋出馬表 | 5.5/3.1 |

### (b) 解約前に JV DB からシードが必要（59 列）

| 特徴量群 | 列数 | 理由 | 何をエクスポートするか |
|---|---|---|---|
| G4 通算成績、G10 条件別 | 18 | 生涯の全戦績が必要（db 馬ページで代わりがきくかは未検証） | RACE（RA・SE）2014-01-01〜解約日 |
| G8 スピード指数 | 7 | 基準タイム表、過去走の馬場差、生涯ベスト | RACE（RA・SE）全期間。あれば WS で作った基準タイム表も |
| G9 Elo | 6 | 2014 年からの全レースを時系列で計算 | RACE 全期間と、解約時点の Elo 状態（KettoNum→Elo、EloSurface、直近 3 走の推移） |
| G11 騎手、G12 調教師、G13 馬主 | 28 | 2014 年起点の累積（窓なし） | RACE 全期間。馬主の対応付けには SE の馬主名か BN マスタ |

シードの後は、collector が保存している**全 JRA レースの結果ページ（2026-12-12 から）で差分更新**できる。馬主は db ページを別途取る必要がある。

### (c) プレミアムが必要（16 列）

G15 の調教 16 列すべて。ただしプレミアムに入っても、**① 全馬の母集団を使った Z 値（Time4Z・Lap1Z の 4 列）、② 14 日間に何本乗ったか（Count14d）、③ FastCount の閾値**を JV と同じ定義で再現できる保証は無い（未検証）。現実的な道は、netkeiba から取れる形で特徴量を定義し直して再学習すること。

### (d) 再現できない／置き換えるか捨てる

| 対象 | 対処 | 精度への影響（定性） |
|---|---|---|
| 調教 16 列（プレミアムに入らない場合） | 捨てる（`select_columns(exclude_prefixes=["HCRel_","WCRel_"])` がすでに使える） | gain では **resid の 12.8%**。resid は市場オッズに上乗せする差分を学ぶモデルなので、市場が織り込んでいない情報として調教は効いている可能性が高い。**EV 判定（買い目）に出る影響は小さくないと予想**するが、ablation は未実施で定量化はできていない |
| 調教の Z 値 4 列（プレミアムでも） | 出走馬の中での Z 値、または蓄積した出走馬の調教分布で標準化して代替 | 分布が変わるので**再学習が必須** |
| 馬主 3 列（対応付けに失敗した場合） | netkeiba の馬主 ID で履歴を付け直す（シード側は名前で照合）か、捨てる | gain 3.5/2.0。中程度 |
| HassoTime の 1 分ずれ | netkeiba の時刻を JV の値に寄せる（原因を調査） | 0.3/0.4。軽微 |
| 地方・海外の走の混入 | JRA の場コードで除外 | 除外しないと、近走・通算の特徴量全体にずれが出る |

重要度データはモデル内の gain だけで、**特徴量を落としたときの精度劣化を測った結果はリポジトリに無い**。解約前に下の手順 1 で測っておくことを強く推奨する。

---

## 4. 推奨する移行の順序

| # | 作業 | 実施場所 | 完了条件 |
|---|---|---|---|
| 1 | **ablation 再学習**: v5 から ① 調教 16 列、② 馬主 3 列、③ 両方を落として、同じ期間で temporal 評価する（logloss、的中率、EV 戦略の回収率） | ワークステーション | プレミアム加入の要否を数字で判断できる |
| 2 | **WS 側の特徴量コードを、このリポジトリへ移す**（`build_nightly_v5_package.py` と、そこから呼ばれる ClassLevel・SpeedFig・Elo・Pace・HCRel の実装） | WS → git | このリポジトリで train_data.csv を再生成でき、差分がゼロ |
| 3 | 入力を JV の生ファイルから**正規化テーブル**（races / entries / results / workouts）に切り替える。JV→正規化の変換を作り、v5 と同じ値が出ることを確認する | WS | 144 列が一致 |
| 4 | netkeiba→正規化の変換（出馬表・5走表・結果・オッズ。出馬表は突合済み）と、結果ページからの差分更新処理を作る | mini PC | 解約前の週末に、netkeiba から作った特徴量と VAN パッケージを並行比較し、4 週以上一致することを確認 |
| 5 | 調教について決める。手順 1 の結果をもとにプレミアムを試す（1 ヶ月）か、調教なしで行くか | — | 方針が決まっている |
| 6 | v6 を再学習する（netkeiba で作れる特徴量だけ＋近似した調教）。v5 とホールドアウトで比較する | WS（月次で再学習するなら mini PC は重いので要検討） | v6 の性能が v5 から許容範囲内 |
| 7 | 最終エクスポート（下のチェックリスト）をしてから解約 | Windows / WS | チェックリストがすべて完了 |

---

## 5. 解約前のエクスポート・チェックリスト

- [ ] **RACE**（RA・SE・HR を含む）生ファイル `RACE_*.txt`: **2014-01-01〜最終開催日**（学習データの開始日 2014-01-01 に合わせる。Elo の助走期間を取るなら、取得できる最古の年から）
- [ ] **SLOP（HC 坂路）** `SLOP_*.txt` / `HC_*.txt`: 2014-01-01〜（馬ごとの自己比較と DaysAgo には生涯分が要る。最大 1848 日を確認済み）
- [ ] **WOOD（WC ウッド）** `WOOD_*.txt` / `WC_*.txt`: 取得できる全期間（JV 側で提供が始まった時期は要確認）
- [ ] **マスタ類（DIFF 系: UM・KS・CH・BN）**: 名前とコードの対応表として（特に馬主。netkeiba の ID と BanusiCode の対応付けに使う）。今は取得していないはずなので、一度取得する
- [ ] **O1・WH**（任意）: v5 の特徴量には不要。過去のオッズ推移を使ったバックテストを残したいなら
- [ ] 加工済みデータ: `data/datasets/train_data.csv`（最新は 805,614 行、2014-01-01〜2026-12-06。解約直前に再生成する）、最新の `prediction_base`、モデル類
- [ ] **WS リポジトリ `/home/k/projects/jra-van` を丸ごと保全**（commit acaf50d と未コミット分を push するか tar で保存）
- [ ] 中間状態: Elo の最終状態、スピード指数の基準タイム表、調教の母集団統計（WS で作っていれば）
- [ ] 検証: `src/data_loader/audit_raw_coverage.py` で年ごとのレース数を確認し、チェックサムを取る
- [ ] 重なり期間: collector のアーカイブ（2026-12-12 から）と JV データが**最低 4 週重なっている**こと。スピード指数・Elo・騎手成績を差分更新した結果の照合に使う
- [ ] JRA-VAN の規約で、解約後も蓄積データを利用してよいかを確認する
