import './style.css'
import { createSidebar } from './ui/sidebar.js'
import { createNotebookView } from './ui/notebook-view.js'
import { addCell } from './cells/cell-registry.js'
import { store } from './store.js'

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

// Add a welcome text cell and a JS sample cell by default
if (!store.state.cells.length) {
  addCell('text')
  store.update(s => {
    s.cells[0].content = `# Welcome to BrowserDataAnalytics 📊

A lightweight, browser-only data analysis notebook.

**Getting started:**
1. Load a CSV file from the **Datasets** panel on the left
2. Add a **JS cell** to analyze data using \`datasets\` and \`utils\`
3. Add a **Table** or **Chart** cell to visualize your data
4. Save your notebook as JSON to pick up later

**Keyboard shortcuts:**
- \`Shift+Enter\` — Run JS cell
- Double-click — Edit Text cell
`
  })

  addCell('javascript')
  store.update(s => {
    s.cells[1].content = `// Example: explore loaded datasets
// datasets is an object: { datasetName: rowArray[] }
console.log('Available datasets:', Object.keys(datasets))

// Preview first dataset
const [name, data] = Object.entries(datasets)[0] ?? []
if (data) {
  console.log(\`\${name}: \${data.length} rows\`)
  return utils.preview(data, 10)
}
return 'Load a CSV file from the sidebar first!'`
  })
}
