# Tool A拡張 — インタラクティブ・プロトタイプ (2026-07-12, PL-22整合版)

`wcm-pl/wcm_pl_v1_7_PL22.py` の探索ロジック（超立体選択・木構造探索・soft collapse）を
ブラウザ上で試すための単体HTMLプロトタイプです。ビルド不要、ブラウザで直接開くだけで
動作します（外部通信なし、ダミーデータで動作するデモ段階のツールです）。

| ファイル | 内容 |
|---|---|
| `wcm_solid_selector_prototype.html` | ①超立体選択：N（サンプル数）と探索用しきい値から、E8/Cell600/D5/Cell24/Cell16/Cell5のどれが使えるかを判定するラダー表示 |
| `wcm_tree_explorer_prototype_4_.html` | 木構造探索：超立体を自動引継/手動切替しながらデータを深掘りするナビゲーション |
| `wcm_softmax_prototype.html` | soft collapse（`SoftmaxSensor`）のτ（温度）依存性を24頂点の棒グラフで可視化 |

## 2026-07-12時点の既知の制約

- 実データ未接続（Tool Dのタイムラインhoverからの供給は今後の接続予定）。表示される
  raw affinity値はすべてシード付き擬似乱数によるダミーデータです。
- `wcm_softmax_prototype.html` の「窓あたり24次元raw affinity 1本」は、本体の
  `Sensor.soft_shape_vec()`（点ごとにsoftmaxを取って平均する処理）を単純化した近似表示です。
- 超立体レジストリ（頂点数・risk_level）は `wcm_pl_v1_7_PL22.py` の
  `same_sign_vertex_risk()` を実行して得た実測値と同期済みです（2026-07-12整合作業）。
  ライブラリ側にセンサーを追加した場合はこのレジストリも手動で追従させる必要があります。
