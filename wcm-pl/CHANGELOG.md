# WCM-PL CHANGELOG

セッションログから再構成した変更履歴です。日付はおおむね機能が確立された日。
「PL-n」は機能単位の通し番号（このライブラリ内での呼称）。

## v1.7 — 2026-07-12 (PL-21, PL-22)

- **PL-21 `connection_audit`**: Bridge Paper群が主張するドメイン間の数値一致を
  STRUCTURAL（構造的・機構的接続）/ NUMERICAL（数値的偶然）/ UNDETERMINED に分類する
  監査フレームワーク。`ConnectionCriterion`（DERIVABILITY / ROBUSTNESS /
  INDEPENDENT_REPLICATION / NOVEL_PREDICTION）の4基準、未評価はNUMERICAL側に倒す
  デフォルト設計。
- **PL-22 外れ値レバレッジ診断**: `normalization_scale_sensitivity(data, trim_frac)`
  （外れ値側：leverage = 全体スパン/トリム済みスパン、LOW/MODERATE/HIGH）と
  `build_shuffle_noise_floor_pooled()` / `depth_curve_sensor_pooled_shuffled()`
  （正規化側：複数窓プール参照サンプルでnull floorを安定化）。
  「外れ値」と「正規化」は別概念だが両者の相互作用が実際の破綻を引き起こす、という
  統一原理を確立（E8/D5のPL-20全同符号頂点共鳴、Prime Gapsの外れ値過多、Chenの
  窓境界運、いずれも同一原則の現れ）。
- 実JMA地震カタログ（N=4,467,480）でE8(#18)・D5(#13)の2件のNEGATIVE_RECORDを定量決着。
- NEGATIVE_RECORD #14（FNN vs 増分的重要度の不一致）を「相関記憶長 vs 位相次元」という
  異なる概念を測っていたと判明・解決。

## v1.6 — 2026-07-11 (PL-20)

- **PL-20 `same_sign_vertex_risk(sensor)`**: 任意のSensorに対し、全軸同符号になる
  厳密な頂点を持つか機械的に判定する監査関数（CATASTROPHIC / MODERATE / LOW）。
  NEGATIVE_RECORD #18（E8Sensorの大規模地震カタログでの病的崩壊）の根本原因
  （全同符号頂点への共鳴）を恒久的に検出できるようにした。
- `D5Sensor` を正式に本体へ統合（40頂点、D5ルート系 ±e_i±e_j/√2）。
- センサー・リスク一覧を確定：E8(CATASTROPHIC)・Cell600(CATASTROPHIC)・
  D5/Cell24/Cell16/Cell5(LOW)。

## v1.5 — 2026-07-11 (PL-16〜PL-19)

- PL-16 windowed-shuffleサロゲート帰無モデル、PL-16b 検出力分析ツール
  （1標本 vs 2標本の必要N式を区別）。
- PL-17 E8適応切り替え、PL-18 Cell16/Cell5センサー、PL-19 カスケードラダー
  （`greedy_descent_ladder`、depth-indexed nullの落とし穴を回避）。
- E8Sensorの大規模カタログ病的崩壊（NEGATIVE_RECORD #18）を発見（原因は次バージョンで特定）。
- `greedy_descent_sensor()` の `norm_method` 無視バグを `_normalize_generic()` で修正。

## v1.4以前 — 2026-06〜07上旬 (PL-1〜PL-15)

- PL-1〜PL-13: `Sensor` 抽象基底クラス設計、cosD構造的不変性、`ClaimMode`
  （SCREENING/STATISTICAL）、探索幅・clarity指数。
- `Cell24Sensor`（24頂点、F4対称性、WCM原型）・`Cell600Sensor`（120頂点）・
  `E8Sensor`（240頂点、8次元）を実装。
- `required_n_for_effect_size` / `required_n_for_effect_size_two_sample`
  （AUDIT-3、検出力分析からの必要N逆算）。
- アトラクター動物園（12系統）のhonest windowed-shuffle null下での遡及監査。

## v1.0 (GitHub公開版) — 2026年前半

- `core/cds_engine.py`（`CDSEngine` / `CDSEngineExtended`）、`core/cds_highdim.py`
  （`CELL24_UNIT`）ベースの最初の公開アーキテクチャ。本CHANGELOGが追跡する
  `wcm_pl_*.py` 系列とはクラス設計が異なる、別系統のコードベース。

---

*このファイルは2026-07-12時点のセッション記録から再構成したものです。日付・版番号に
誤差がある可能性があります。正確な一次情報はZenodo公開済みのBridge Papersおよび
コード内のdocstringを参照してください。*
