# BrowserDataAnalytics

ブラウザだけで動く、JSベースの軽量データ分析Notebook。サーバ不要・ローカル完結。

---

## 特徴

- **完全ブラウザ実行** — サーバ通信なし、ローカルファイルのみ
- **データの永続化なし** — タブを閉じればすべて消える（機密データ向け）
- **Notebookスタイル** — セルを追加・並び替えながら分析を組み立てる
- **機械学習内蔵** — brain.js による回帰・分類・時系列予測
- **JSON保存/復元** — ノートブーク全体（データ含む）をローカルに保存・再開可能

---

## セットアップ

```bash
pnpm install
pnpm dev       # 開発サーバ起動 → http://localhost:3000
pnpm build     # dist/ に本番ビルド
```

---

## 画面構成

```
┌─────────────────┬──────────────────────────────────────────┐
│  Datasets       │  ノートブックエリア                        │
│  サイドバー      │                                          │
│                 │  [+ Text] [+ JS] [+ Table] [+ Chart] [+ ML]│
│  monthly_sales  │  [▶▶ Run All JS] [💾 Save] [📂 Load]     │
│  user_activity  │                                          │
│                 │  ┌─────────────────────────────────────┐ │
│  + CSV          │  │ ⠿ Text  │              ▾ ✕         │ │
│                 │  │  Markdownプレビュー                   │ │
│                 │  └─────────────────────────────────────┘ │
│                 │  ┌─────────────────────────────────────┐ │
│                 │  │ ⠿ JS    │  ▶ Run        ▾ ✕        │ │
│                 │  │  コードエディタ                       │ │
│                 │  │  ─── 出力 ───                        │ │
│                 │  └─────────────────────────────────────┘ │
└─────────────────┴──────────────────────────────────────────┘
```

---

## セルの種類

### Text セル
Markdown で分析メモや説明を記述。ダブルクリックで編集、`Shift+Enter` でプレビューに戻る。

### JS セル
JavaScriptを実行。`Shift+Enter` で実行。セル内で以下のグローバル変数が使用可能。

| 変数 | 内容 |
|------|------|
| `datasets` | 読み込んだデータセット `{ データセット名: 行配列[] }` |
| `utils` | 分析ユーティリティ（後述） |
| `brain` | brain.js ライブラリ |
| `console` | ログ出力（セル下に表示） |

`return` した値は自動でテーブル・グラフ・JSONとして表示される。

```js
// 例: 製品ごとの売上集計
const sales = datasets.monthly_sales
const byProduct = utils.groupBy(sales, 'product')
return Object.entries(byProduct).map(([product, rows]) => ({
  product,
  total_revenue: rows.reduce((a, r) => a + r.revenue, 0),
}))
```

### Table セル
データセットを選択してテーブル表示。列ヘッダークリックでソート、テキストボックスで全列検索。

### Chart セル
データセット・グラフ種別・X軸・Y軸を選択して `▶ Render`。Y軸は複数選択可能（複数系列表示）。
グラフ種別: **bar / line / pie**。描画後に `🖼 PNG保存` でダウンロード可能。

### ML セル
brain.js を使った機械学習。タスクを選んで列を指定し `▶ Train`。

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
// summarize の例
return utils.summarize(datasets.monthly_sales, {
  revenue: ['sum', 'mean', 'max'],
  sales:   ['sum', 'mean'],
})

// plot の例
const monthly = utils.groupBy(datasets.monthly_sales, 'month')
const data = Object.entries(monthly).map(([month, rows]) => ({
  month,
  total: rows.reduce((a, r) => a + r.revenue, 0),
}))
return utils.plot(data, { type: 'line', x: 'month', y: 'total', title: '月次売上' })
```

---

## ML セル詳細

### 回帰（数値予測）

数値の特徴量から別の数値を予測する。学習後に RMSE・MAE と実測 vs 予測グラフを表示。

**サンプルデータ `monthly_sales` での例**

| 設定 | 値 |
|------|----|
| データセット | `monthly_sales` |
| 特徴量 | `sales`、`cost` |
| 予測対象 | `revenue` |
| Iterations | 2000 |

`sales`（販売数）と `cost`（原価）から `revenue`（売上）を予測するモデルを学習する。
Train 後に表示される実測 vs 予測の折れ線グラフで精度を確認できる。

---

### 分類（カテゴリ予測）

数値の特徴量からカテゴリラベルを予測する。精度（Accuracy）とクラス別精度バーチャートを表示。

**サンプルデータ `user_activity` での例**

| 設定 | 値 |
|------|----|
| データセット | `user_activity` |
| 特徴量 | `sessions`、`bounce_rate`、`avg_duration` |
| 予測対象 | `page` |
| Iterations | 2000 |

アクセス指標（セッション数・直帰率・平均滞在時間）のパターンからページ種別（Home / Product / Blog）を予測するモデルを学習する。  
学習後に「推論」セクションが表示され、別のデータセットを選んで予測列を付加したCSVをダウンロードできる。

> **注意**: このサンプルはデモ用途。15行と少ないため精度への過度な期待は禁物。

---

### 時系列予測

数値の系列データから未来の値を予測する（LSTM）。予測値テーブルと折れ線グラフを表示。

**サンプルデータ `user_activity` での例**

| 設定 | 値 |
|------|----|
| データセット | `user_activity` |
| 時系列列 | `sessions` |
| 予測ステップ数 | `3` |
| Iterations | `500` |

`sessions` の過去の推移パターンを学習し、次の3ステップの値を予測する。  
グラフでは直近10件の実績値と予測値を連続した折れ線で表示する。

> **注意**: `monthly_sales` は同月に複数製品の行が混在しているため、純粋な時系列として扱うには製品ごとに絞り込むことを推奨。

```js
// JS セルで Laptop のみ抽出して時系列を作る例
const laptop = utils.filterRows(datasets.monthly_sales, r => r.product === 'Laptop')
return utils.sortBy(laptop, 'month')
// → 抽出結果を CSV 保存してから ML セルで使う
```

---

## 推論ワークフロー

1. ML セルで学習（`▶ Train`）
2. Train 後に表示される「推論」セクションで推論データセットを選択
3. 学習時の特徴量と推論データセットの列名が異なる場合はドロップダウンでマッピング
4. `▶ 推論実行` → 予測列（`predicted_列名`）が追加されたテーブルを表示
5. `💾 CSVダウンロード` で結果を保存

---

## ノートブックの保存と復元

- **💾 Save** — セル構成・データセット（データ含む）をJSONとしてダウンロード
- **📂 Load** — 保存したJSONを読み込んで完全復元（Table・Chart・MLの設定も反映）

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
| [CodeMirror 6](https://codemirror.net/) | コードエディタ |
| [Chart.js](https://www.chartjs.org/) | グラフ描画 |
| [brain.js](https://brain.js.org/) | 機械学習（NN・LSTM） |
| [marked](https://marked.js.org/) | Markdown パーサ |
| [PapaParse](https://www.papaparse.com/) | CSV パーサ |
| [DOMPurify](https://github.com/cure53/DOMPurify) | HTMLサニタイズ |
