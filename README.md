# BrowserDataAnalyticsNotebook

ブラウザだけで動く、JSベースの軽量データ分析Notebook。サーバ不要・ローカル完結。

※これは試作プロジェクトであり、依存関係は固定しており、積極的にメンテナンスされません。プルリクエストはレビューされない場合があります。

---

## 特徴

- **完全ブラウザ実行** — サーバ通信なし、ローカルファイルのみ
- **データの永続化なし** — タブを閉じればすべて消える（機密データ向け）
- **Notebookスタイル** — セルを追加・並び替えながら分析を組み立てる
- **機械学習内蔵** — TensorFlow.js による回帰・分類・時系列・クラスタリング・異常検知
- **JSON保存/復元** — ノートブック全体（データ含む）をローカルに保存・再開可能

---

## セットアップ

```bash
pnpm install --frozen-lockfile
pnpm dev       # 開発サーバ起動 → http://localhost:3000
pnpm build     # dist/ に本番ビルド
```

---

## 画面構成

```
┌─────────────────┬──────────────────────────────────────────┐
│  データセット    │  ノートブックエリア                        │
│  サイドバー      │                                          │
│                 │  [+テキスト] [+JS] [+テーブル] [+グラフ] [+ML]│
│  monthly_sales  │  [▶▶ JS全実行] [💾 保存] [📂 読込]       │
│  user_activity  │                                          │
│                 │  ┌─────────────────────────────────────┐ │
│  + CSV          │  │ ⠿ Text  │              ▾ ✕         │ │
│                 │  │  Markdownプレビュー                   │ │
│                 │  └─────────────────────────────────────┘ │
│                 │  ┌─────────────────────────────────────┐ │
│                 │  │ ⠿ ML   │  ▶ Train      ▾ ✕        │ │
│                 │  │  タスク・アルゴリズム選択               │ │
│                 │  │  ─── 結果 ───                        │ │
│                 │  └─────────────────────────────────────┘ │
└─────────────────┴──────────────────────────────────────────┘
```

---

## セルの種類

### テキストセル
Markdown で分析メモや説明を記述。ダブルクリックで編集、`Shift+Enter` でプレビューに戻る。

### JS セル
JavaScriptを実行。`Shift+Enter` で実行。セル内で以下のグローバル変数が使用可能。

| 変数 | 内容 |
|------|------|
| `datasets` | 読み込んだデータセット `{ データセット名: 行配列[] }` |
| `utils` | 分析ユーティリティ（後述） |
| `console` | ログ出力（セル下に表示） |

`return` した値は自動でテーブル・グラフ・JSONとして表示される。

### テーブルセル
データセットを選択してテーブル表示。列ヘッダークリックでソート、テキストボックスで全列検索。

### グラフセル
データセット・グラフ種別・軸を選択して `▶ 描画`。
グラフ種別: **Bar / Line / Pie**。

- **Bar / Line**: Y軸は複数選択可能（複数系列表示）
- **Pie**: ラベル列と値列を1つずつ選択。同じラベルの値は自動で集計して表示

描画後に `🖼 PNG で保存` でダウンロード可能。

### ML セル
TensorFlow.js を使った機械学習。タスクとアルゴリズムを選んで `▶ Train`。

---

## MLセル — タスクとアルゴリズム

| タスク | アルゴリズム | 実装 | 備考 |
|--------|------------|------|------|
| 回帰（数値予測） | Dense Neural Network | TF.js | |
| 回帰（数値予測） | 線形回帰 | TF.js | |
| 回帰（数値予測） | Ridge回帰 (L2) | TF.js | L2正則化付き線形回帰 |
| 回帰（数値予測） | Lasso回帰 (L1) | TF.js | L1正則化付き線形回帰 |
| 回帰（数値予測） | ランダムフォレスト | 純JS | Epochs欄がN Trees（本数）に変わる |
| 回帰（数値予測） | K-最近傍 (K-NN) | 純JS | K近傍数を指定 |
| 回帰（数値予測） | 決定木 | 純JS | Epochs/LR不要 |
| 分類（カテゴリ予測） | Softmax Neural Network | TF.js | |
| 分類（カテゴリ予測） | ロジスティック回帰 | TF.js | |
| 分類（カテゴリ予測） | ランダムフォレスト | 純JS | Epochs欄がN Trees（本数）に変わる |
| 分類（カテゴリ予測） | K-最近傍 (K-NN) | 純JS | K近傍数を指定 |
| 分類（カテゴリ予測） | 決定木 | 純JS | Epochs/LR不要 |
| 時系列予測 | LSTM | TF.js | |
| 時系列予測 | GRU | TF.js | |
| 時系列予測 | Conv1D | TF.js | |
| クラスタリング | K-Means | 純JS | K-Means++ 初期化 |
| クラスタリング | DBSCAN | 純JS | ε半径・MinPtsを指定、ノイズ点検出あり |
| 異常検知 | Autoencoder | TF.js | |

学習結果には使用アルゴリズム・主要メトリクスが表示される。TF.jsベースのタスクは学習中にリアルタイムのプログレスバーとLoss曲線が表示される。アルゴリズムに応じてEpochs/LR/MaxIter/K近傍数/ε半径 などの入力欄が自動で切り替わる。

---

## MLセル — タスク詳細

### 回帰（数値予測）

数値の特徴量から別の数値を予測する。学習後に RMSE・MAE と実測 vs 予測グラフを表示。

**サンプルデータ `monthly_sales` での例**

| 設定 | 値 |
|------|----|
| データセット | `monthly_sales` |
| タスク | 回帰（数値予測） |
| アルゴリズム | Dense Neural Network |
| 特徴量 | `sales`、`cost` |
| 予測対象 | `revenue` |
| Epochs | 200 |
| LR | 0.001 |

`sales`（販売数）と `cost`（原価）から `revenue`（売上）を予測する。
Train 後に表示される実測 vs 予測の折れ線グラフで精度を確認できる。

---

### 分類（カテゴリ予測）

数値の特徴量からカテゴリラベルを予測する。精度（Accuracy）とクラス別精度バーチャートを表示。

**サンプルデータ `user_activity` での例**

| 設定 | 値 |
|------|----|
| データセット | `user_activity` |
| タスク | 分類（カテゴリ予測） |
| アルゴリズム | Softmax Neural Network |
| 特徴量 | `sessions`、`bounce_rate`、`avg_duration` |
| 予測対象 | `page` |
| Epochs | 300 |
| LR | 0.001 |

アクセス指標（セッション数・直帰率・平均滞在時間）のパターンからページ種別（Home / Product / Blog）を予測する。
学習後に「推論」セクションが表示され、別のデータセットを選んで予測列を付加したCSVをダウンロードできる。

> **注意**: このサンプルはデモ用途。15行と少ないため精度への過度な期待は禁物。

---

### 時系列予測

数値の系列データから未来の値を予測する。予測値テーブルと折れ線グラフを表示。LSTM・GRU・Conv1D から選択できる。

**サンプルデータ `user_activity` での例**

| 設定 | 値 |
|------|----|
| データセット | `user_activity` |
| タスク | 時系列予測 |
| アルゴリズム | LSTM |
| 時系列列 | `sessions` |
| 予測ステップ数 | `3` |
| Window | `4` |
| Epochs | `200` |
| LR | `0.001` |

`sessions` の過去の推移パターンを学習し、次の3ステップの値を予測する。
グラフでは直近の実績値と予測値を連続した折れ線で表示する。

> **注意**: `user_activity` は15行しかないため Window は小さめ（4〜5）を推奨。

---

### クラスタリング

特徴量の分布パターンからデータをグループに自動分類する。結果は散布図（特徴量1 vs 2）でクラスタごとに色分けして表示。

**K-Means**: クラスタ数 `k` と最大反復数 `Max Iter` を指定。K-Means++ による初期化。

**DBSCAN**: ε半径（`ε半径`）と最小点数（`MinPts`）を指定。密度ベースのため任意形状のクラスタを検出でき、孤立点は `noise` として扱われる。

**サンプルデータ `monthly_sales` での例（K-Means）**

| 設定 | 値 |
|------|----|
| データセット | `monthly_sales` |
| タスク | クラスタリング |
| アルゴリズム | K-Means |
| 特徴量 | `sales`、`revenue`、`cost` |
| クラスタ数 (k) | `3` |
| Max Iter | `100` |

売上・収益・コストのパターンから製品・月のデータを3グループに分類する。
散布図でグループの分布を視覚的に確認できる。

---

### 異常検知

正常データのパターンを学習し、再構成誤差が大きい行を異常として検出する（Autoencoder）。
再構成誤差テーブルと誤差バーチャートを表示。

**サンプルデータ `user_activity` での例**

| 設定 | 値 |
|------|----|
| データセット | `user_activity` |
| タスク | 異常検知 |
| アルゴリズム | Autoencoder |
| 特徴量 | `sessions`、`bounce_rate`、`avg_duration` |
| 閾値 (σ倍) | `2` |
| Epochs | `200` |
| LR | `0.001` |

アクセス指標の正常パターンを学習し、平均 + 2×標準偏差を超える再構成誤差を持つ行を異常として検出する。

---

## 推論ワークフロー

学習後はすべてのタスク・アルゴリズムで推論を実行できる。

1. ML セルで学習（`▶ Train`）
2. Train 後に表示される「推論」セクションで推論データセットを選択
3. 学習時の特徴量と推論データセットの列名が異なる場合はドロップダウンでマッピング
4. `▶ 推論実行` → 予測列（`predicted_列名` / `predicted_cluster` / `status` など）が追加されたテーブルを表示
5. `💾 CSVダウンロード` で結果を保存

| タスク | 追加される列 |
|--------|------------|
| 回帰 | `predicted_<対象列名>` |
| 分類 | `predicted_<対象列名>` |
| 時系列 | `step`・`value`（予測ステップと予測値） |
| クラスタリング | `predicted_cluster`（クラスタID または `noise`） |
| 異常検知 | `recon_error`・`status`（正常 / 異常） |

---

## ユーティリティ関数（`utils.*`）

| 関数 | 説明 |
|------|------|
| `utils.preview(data, n)` | 先頭 n 件を返す（デフォルト5件） |
| `utils.selectColumns(data, cols)` | 指定列だけ抽出 |
| `utils.filterRows(data, fn)` | 条件でフィルタ |
| `utils.groupBy(data, key)` | キーでグループ化 |
| `utils.summarize(data, rules)` | 列ごとに統計量を集計（count/sum/mean/min/max/median） |
| `utils.sortBy(data, key, order)` | ソート（order: 'asc' / 'desc'） |
| `utils.unique(data, key)` | ユニーク値の配列を返す |
| `utils.columns(data)` | 列名一覧を返す |
| `utils.plot(data, options)` | グラフを描画（JS セルの return 値として使用） |

```js
// plot の例（JSセルで実行）
const grouped = utils.groupBy(datasets.user_activity, 'page')
const data = Object.entries(grouped).map(([page, rows]) => ({
  page,
  sessions: rows.reduce((a, r) => a + r.sessions, 0),
}))
return utils.plot(data, { type: 'pie', x: 'page', y: 'sessions', title: 'ページ別セッション' })
```

---

## ノートブックの保存と復元

- **💾 保存** — セル構成・データセット（データ含む）をJSONとしてダウンロード
- **📂 読込** — 保存したJSONを読み込んで完全復元（テーブル・グラフ・MLの設定も反映）

> データセットはJSON内に含まれるため、別のブラウザや別セッションでもそのまま復元可能。

---

## セキュリティ

- データはメモリ上のみ。localStorage / sessionStorage / IndexedDB は一切使用しない
- タブを閉じればすべて消える
- CDN不使用。全ライブラリをbundleに同梱（オフライン動作可能）
- Markdown は DOMPurify でサニタイズ済み
- 依存パッケージの脆弱性チェック: `pnpm audit`

---

## 依存ライブラリ

| ライブラリ | 用途 |
|-----------|------|
| [Vite](https://vitejs.dev/) | ビルドツール |
| [TensorFlow.js](https://www.tensorflow.org/js) | 機械学習（DNN・LSTM・GRU・Conv1D・Autoencoder・Ridge/Lasso回帰など） |
| [CodeMirror 6](https://codemirror.net/) | コードエディタ |
| [Chart.js](https://www.chartjs.org/) | グラフ描画（Bar / Line / Pie / Scatter） |
| [marked](https://marked.js.org/) | Markdown パーサ |
| [PapaParse](https://www.papaparse.com/) | CSV パーサ |
| [DOMPurify](https://github.com/cure53/DOMPurify) | HTMLサニタイズ |
