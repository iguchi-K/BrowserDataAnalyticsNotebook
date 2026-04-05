import './style.css'
import { createSidebar } from './ui/sidebar.js'
import { createNotebookView } from './ui/notebook-view.js'
import { addCell } from './cells/cell-registry.js'
import { store } from './store.js'
import { SAMPLE_DATASETS } from './sample-data.js'

const app = document.getElementById('app')

const layout = document.createElement('div')
layout.className = 'app-layout'

const sidebar = createSidebar()
const notebook = createNotebookView()

const main = document.createElement('main')
main.className = 'main-area'
main.appendChild(notebook)

layout.appendChild(sidebar)
layout.appendChild(main)
app.appendChild(layout)

// Initialize with sample data and demo cells
if (!store.state.cells.length) {
  // Load sample datasets into store
  SAMPLE_DATASETS.forEach(ds => {
    store.update(s => {
      s.datasets[ds.name] = {
        name: ds.name,
        data: ds.data,
        columns: Object.keys(ds.data[0]),
        rowCount: ds.data.length,
        fileName: `${ds.name}.csv`,
      }
    })
  })

  // --- Cell 1: Welcome text ---
  addCell('text')
  store.update(s => {
    s.cells[0].content = `# Welcome to BrowserDataAnalytics 📊

ブラウザだけで動く軽量データ分析Notebook。サンプルデータをすぐに試せます。

**サンプルデータ（左パネルに読み込み済み）**
- \`monthly_sales\` — 製品別・月別の売上データ（24行）
- \`user_activity\` — ページ別のWebアクセスログ（15行）

**操作方法:**
- **JS セル**: \`Shift+Enter\` で実行 / \`datasets.データセット名\` でアクセス
- **Text セル**: ダブルクリックで編集、\`Shift+Enter\` でプレビューに戻る
- **Table セル**: データセットを選んでソート・検索
- **Chart セル**: 軸を選んで ▶ Render でグラフ描画
- 上部の **💾 Save / 📂 Load** でノートブックをJSON保存・復元
`
  })

  // --- Cell 2: JS analysis cell ---
  addCell('javascript')
  store.update(s => {
    s.cells[1].content = `// 売上サマリーを集計して表示
const sales = datasets.monthly_sales

// 製品ごとの合計売上
const byProduct = utils.groupBy(sales, 'product')
const summary = Object.entries(byProduct).map(([product, rows]) => ({
  product,
  total_sales: rows.reduce((a, r) => a + r.sales, 0),
  total_revenue: rows.reduce((a, r) => a + r.revenue, 0),
  profit: rows.reduce((a, r) => a + (r.revenue - r.cost), 0),
}))

return utils.sortBy(summary, 'total_revenue', 'desc')`
  })

  // --- Cell 3: Table cell ---
  addCell('table')
  store.update(s => {
    s.cells[2].content = {
      datasetId: null,
      searchQuery: '',
      sortCol: null,
      sortDir: 'asc',
    }
  })

  // --- Cell 4: Chart cell ---
  addCell('chart')
  store.update(s => {
    s.cells[3].content = {
      datasetId: null,
      chartType: 'bar',
      xCol: null,
      yCols: [],
      title: '',
    }
  })

  // --- Cell 5: TF cell ---
  addCell('tf')
  store.update(s => {
    s.cells[4].content = {
      datasetId: null,
      task: 'regression',
      featureCols: [],
      targetCol: null,
      timeseriesCol: null,
      forecastSteps: 5,
      epochs: 100,
      learningRate: 0.001,
      windowSize: 5,
    }
  })
}
