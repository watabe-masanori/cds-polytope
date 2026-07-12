# WCM-PL — WCM Programming Library (research code, v1.7 / PL-22)

> **このフォルダとリポジトリ本体(`core/`, `selector/`, `simulators/`, `examples/`)との関係**
> `core/cds_engine.py` 系（`CDSEngine` / `CDSEngineExtended` / `CELL24_UNIT`）は本リポジトリの
> 最初の公開版（v1.0）です。その後の研究は `wcm_pl_v1_7_PL22.py` という単一ファイルの
> ライブラリ上で継続され、`core/` とは**別のAPI・別のクラス体系**（`Sensor` 抽象基底クラス、
> `ClaimMode`、PL-1〜PL-22の機能群）に発展しました。両者は現時点では統合されておらず、
> 別々のコードベースとして併存しています。統合（`core/`をこちらのSensorベースに移行するか、
> 別パッケージとして両立させるか）は今後の検討事項です。

## これは何か

`wcm_pl_v1_7_PL22.py` は、24-cell多胞体・E8ルート系などの高次元幾何学を使って時系列/イベント
データの構造（臨界遷移・自己相関・次元）を検出するための研究用Pythonライブラリです。
地震カタログ・台風トラック・鳥声・素数ギャップ・量子固有値・LLM内部状態など、複数ドメインへの
横展開実験（Bridge Papers、下記）の基盤コードです。

PL-1〜PL-22という番号は、開発過程で追加された機能単位の通し番号です（Pull Requestの代わりに
セッションログ上で採番）。詳細な追加履歴は `CHANGELOG.md` を参照してください。

## センサー・レジストリ（2026-07-12 実測・監査済み）

`same_sign_vertex_risk()`（PL-20）を全センサーに対して実行し、直接確認した結果です。
CATASTROPHIC risk のセンサーは、全軸が同符号になる頂点を厳密に持つため、右に裾の重い
生データをminmax正規化すると単一頂点に病的崩壊しうる（NEGATIVE_RECORD #18で発見）ので、
大規模・重裾データに対してはrank正規化を使うか、使用を避けてください。

| センサー | 頂点数 | 次元 | risk_level |
|---|---:|---:|---|
| E8Sensor | 240 | 8 | **CATASTROPHIC** |
| Cell600Sensor | 120 | 4 | **CATASTROPHIC** |
| D5Sensor | 40 | 5 | LOW |
| Cell24Sensor | 24 | 4 | LOW |
| Cell16Sensor | 8 | 4 | LOW |
| Cell5Sensor | 5 | 4 | LOW |

## 使い方（最小例）

```python
from wcm_pl_v1_7_PL22 import Cell24Sensor, greedy_descent_sensor, same_sign_vertex_risk
import numpy as np

sensor = Cell24Sensor()
print(same_sign_vertex_risk(sensor))

data = np.random.uniform(-1, 1, size=(5000, 4))
trace = greedy_descent_sensor(data, sensor, max_depth=6, min_points=12)
for cp in trace:
    print(cp.depth, cp.n_points, cp.observed_cosD)
```

## フォルダ構成

```
wcm-pl/
├── wcm_pl_v1_7_PL22.py     ライブラリ本体（v1.7、PL-1〜PL-22実装済み）
├── CHANGELOG.md             v1.0からv1.7までの変更履歴
├── research_scripts/        個別ドメイン検証・図表生成スクリプト
│   ├── start_index_robustness_9systems.py
│   ├── fnn_vs_incremental_importance_pl14.py
│   ├── make_bridgez_figures.py
│   └── build_bridgez_update.py
└── figs/                    上記スクリプトが生成した図
    ├── fig1_chen_stabilization.png
    └── fig2_leverage_vs_zcv.png
```

## 関連する公開済み論文（Zenodo / ESSOAr / Seismica）

- Bridge Paper Z v1.1（アトラクター動物園カタログ）: DOI 10.5281/zenodo.21317606
- Bridge Paper R（太陽フレア×WCM）: DOI 10.5281/zenodo.21309302
- Bridge Paper Q（量子計算×WCM）: DOI 10.5281/zenodo.21095830
- Bridge Paper L v1.1（LLM×WCM）: DOI 10.5281/zenodo.21019244
- Bridge Paper P（光合成×WCM）: DOI 10.5281/zenodo.20912812
- Bridge Papers G/W/E/N/X（統合）: DOI 10.5281/zenodo.20966908
- Paper 1（Kp指数相関）: ESSOAr DOI 10.22541/essoar.15003401/v1

*このファイルは2026-07-12、GitHub未更新（v1.0のまま）の解消作業の一環として作成されました。*
