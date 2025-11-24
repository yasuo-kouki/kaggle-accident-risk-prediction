# Kaggle Playground Series S5E4: Accident Risk Prediction

Kaggle Playground Series Season 5 Episode 4 における事故リスク予測コンペ（回帰タスク）の再現・派生実験をまとめたリポジトリです。EDA から複数の木系モデル・ディープラーニング・加重アンサンブルまで段階的に検討し、最終的に Public LB 0.05553（394/2401, Bronze）を達成しました。

- 主タスク: 連続値ターゲット（事故件数）の回帰
- 主な成果: 5 モデル加重アンサンブル + 誤差解析に基づく特徴量改善

## リポジトリ構成

```
kaggle-accident-risk-prediction/
├─ README.md                 # 本ファイル
├─ beginner-friendly-catboost-optimization-guide.ipynb
├─ optimized-weighted-ensemble-of-four-tree-models.ipynb
├─ output.png                # 予測結果の可視化サンプル
├─ data/                     # Kaggle 提供データ（要ダウンロード）
├─ project/
│  ├─ catboost.ipynb
│  ├─ lightgbm.ipynb
│  ├─ xgboost.ipynb
│  ├─ deeplearnig.ipynb
│  ├─ hybrid_project.ipynb   # モデル統合・アンサンブル
│  ├─ data_anlays.ipynb      # 探索的データ解析
│  └─ model/                 # 保存済み学習済みモデル
├─ submit/                   # 生成済み提出ファイル群
└─ 残差プロット完全解説ガイド.pdf  # 誤差分析ノート
```

> `data/` 以下の CSV は Kaggle からダウンロードしたものを配置してください（Git には含まれません）。

## 実行環境

- Python 3.10+
- 主要ライブラリ
  - `numpy`, `pandas`, `scikit-learn`
  - `xgboost`, `lightgbm`, `catboost`
  - `tensorflow` / `keras`
  - `matplotlib`, `seaborn`
- ノートブック実行を前提に `jupyter` / `ipykernel` を利用

`pip install -r requirements.txt` は用意していないため、`pip install -U numpy pandas scikit-learn xgboost lightgbm catboost tensorflow matplotlib seaborn` などで環境を揃えてください。

## データセット

- 元データは Kaggle Playground Series S5E4 が提供するシミュレート事故データ
- 欠損はなく、カテゴリ列もダミー化済み
- 追加で一部特徴量（カーブ比率など）を自前で生成
- 訓練/テスト CSV をそのまま `data/` に配置して利用

## 再現手順

1. リポジトリを取得
   ```bash
   git clone https://github.com/<your-account>/kaggle-accident-risk-prediction.git
   cd kaggle-accident-risk-prediction
   ```
2. Kaggle から `train.csv`, `test.csv`, `sample_submission.csv` をダウンロードし `data/` に配置
3. 必要ライブラリをインストール
4. Jupyter Lab/Notebook を起動し `project/` 配下のノートを順に実行
5. `submit/` に生成された CSV を Kaggle に提出

## ノートブックガイド

| Notebook | 概要 |
| --- | --- |
| `project/data_anlays.ipynb` | EDA・相関分析・残差/QQ プロット |
| `project/xgboost.ipynb` | ベースライン XGBoost（MAE/MSE チェック） |
| `project/lightgbm.ipynb` | LightGBM でのロバスト性確認 |
| `project/catboost.ipynb` | カテゴリ・外れ値に強い CatBoost 実験 |
| `project/deeplearnig.ipynb` | DNN による学習と早期終了の検証 |
| `project/hybrid_project.ipynb` | 全モデルの推論結果を集約し重み最適化 |
| `beginner-friendly-catboost-optimization-guide.ipynb` | CatBoost チューニング手順の解説 |
| `optimized-weighted-ensemble-of-four-tree-models.ipynb` | 公開用アンサンブル Notebook（Kaggle Bronze） |

## モデル＆スコア

| モデル | CV/Val 指標 | Public LB | コメント |
| --- | --- | --- | --- |
| XGBoost (baseline) | MSE 0.003165 / RMSE 0.04366 / R2 0.885 | 0.05569 (1173/2024) | 追加特徴量なし |
| XGBoost (+curve feature) | - | 0.05564 (991/2028) | カーブ比率を追加 |
| Deep Learning (DNN) | MSE 0.00326 / MAE 0.0443 / R2 0.882 | 0.05650 | 木系より劣勢 |
| LightGBM | - | 0.05568（特徴量なし） / 0.05570（あり） | 外れ値耐性はあるが改善限定 |
| RandomForest | - | 0.05562 | 単独モデル最高 |
| CatBoost | - | 0.05558 | 低値の誤差が改善 |
| Hybrid (XGB + DNN) | - | 0.05566 | DNN の貢献 0 に収束 |
| Final 5-model Ensemble | - | **0.05553 (394/2401)** | 重み: Cat 0.4098 / XGB 0.3310 / LGB 0.2590 / RF 0.0002 / DNN 0 |

アンサンブル重みは `project/hybrid_project.ipynb` で `scipy.optimize` を使って最適化しています。DNN と RandomForest は最適化の結果ほぼ 0 になり、CatBoost + XGBoost の 2 本柱でスコアを稼いでいることが明確になりました。

## 誤差・特徴量分析

- 残差平均は -0.00018 と偏りは小さいが、高リスク領域で過小予測の傾向あり
- Q-Q プロットで極端な外れ値が多数確認できたため、ロバストスケーリングや外れ値切り捨てを試行
- Discussion 由来の派生特徴量（道路曲率・差分比率など）は重要度上昇に寄与した一方、スコア改善は限定的
- 特徴量を 1 つずつ追加して MAE を検証する「逐次追加テスト」が有効だった

詳細は `残差プロット完全解説ガイド.pdf` と各ノートブックの考察セクションを参照してください。

## 主要な学び

- **木系モデルの強み**: 今回の構造化データでは樹木系アルゴリズムが圧倒的に強く、DNN の寄与は最小限
- **アンサンブル最適化**: 重みは勘に頼らず最適化で推定することで、不要モデルの切り捨て判断が容易
- **残差分析の重要性**: QQ プロット・誤差ヒストグラムから改善方針を素早く立案できた
- **コミュニティ活用**: Discussion / 公開ノートを素早く取り込み、手戻りを減らせた

## 今後の TODO

- 目的変数の分位点別ロス（Quantile Loss）での再学習
- CatBoost のカテゴリ処理を活かした追加特徴量の再設計
- Optuna 等で複数モデルのハイパーパラメータを自動最適化

## ライセンス

特段のライセンス指定はありません。データの利用条件は Kaggle 規約に従ってください。
# kaggle-accident-risk-prediction
