import { store } from '../store.js'
import { addCell } from '../cells/cell-registry.js'
import { createCellView } from './cell-view.js'
import { executeJSCell } from '../cells/js-executor.js'

export function createNotebookView() {
  const container = document.createElement('div')
  container.className = 'notebook-container'

  // ---- Top toolbar ----
  const topbar = document.createElement('div')
  topbar.className = 'notebook-topbar'

  const title = document.createElement('h1')
  title.className = 'notebook-title'
  title.textContent = '📊 BrowserDataAnalytics'

  const addBtns = document.createElement('div')
  addBtns.className = 'add-cell-btns'

  const CELL_TYPES = [
    { type: 'text',       label: '+ Text',  title: 'Add Text (Markdown) cell' },
    { type: 'javascript', label: '+ JS',    title: 'Add JavaScript cell' },
    { type: 'table',      label: '+ Table', title: 'Add Table cell' },
    { type: 'chart',      label: '+ Chart', title: 'Add Chart cell' },
    { type: 'ml',         label: '+ ML',    title: 'Add Machine Learning cell' },
  ]

  CELL_TYPES.forEach(({ type, label, title: btnTitle }) => {
    const btn = document.createElement('button')
    btn.className = 'btn-add-cell'
    btn.textContent = label
    btn.title = btnTitle
    btn.addEventListener('click', () => {
      const activeId = store.state.activeCell
      addCell(type, activeId)
    })
    addBtns.appendChild(btn)
  })

  const runAllBtn = document.createElement('button')
  runAllBtn.className = 'btn-run-all'
  runAllBtn.textContent = '▶▶ Run All JS'
  runAllBtn.title = 'Run all JavaScript cells top to bottom'
  runAllBtn.addEventListener('click', runAllCells)

  const saveBtn = document.createElement('button')
  saveBtn.className = 'btn-save'
  saveBtn.textContent = '💾 Save'
  saveBtn.title = 'Save notebook as JSON'
  saveBtn.addEventListener('click', saveNotebook)

  const loadBtn = document.createElement('button')
  loadBtn.className = 'btn-load'
  loadBtn.textContent = '📂 Load'
  loadBtn.title = 'Load notebook from JSON'
  loadBtn.addEventListener('click', () => loadFileInput.click())

  const loadFileInput = document.createElement('input')
  loadFileInput.type = 'file'
  loadFileInput.accept = '.json'
  loadFileInput.style.display = 'none'
  loadFileInput.addEventListener('change', () => {
    const file = loadFileInput.files[0]
    if (!file) return
    loadNotebook(file)
    loadFileInput.value = ''
  })

  topbar.append(title, addBtns, runAllBtn, saveBtn, loadBtn, loadFileInput)

  // ---- Cells area ----
  const cellsArea = document.createElement('div')
  cellsArea.className = 'cells-area'

  const cellViewMap = new Map()

  function renderCells() {
    const cells = store.state.cells
    // Remove cells no longer in store
    for (const [id, el] of cellViewMap) {
      if (!cells.find(c => c.id === id)) {
        el.remove()
        cellViewMap.delete(id)
      }
    }

    // Add/reorder cells
    cells.forEach((cell, idx) => {
      let el = cellViewMap.get(cell.id)
      if (!el) {
        el = createCellView(cell)
        cellViewMap.set(cell.id, el)
      }
      // Ensure correct position
      const current = cellsArea.children[idx]
      if (current !== el) {
        cellsArea.insertBefore(el, current || null)
      }
    })

    // Active state
    cellViewMap.forEach((el, id) => {
      el.classList.toggle('cell-active', id === store.state.activeCell)
    })

    if (!cells.length) {
      if (!cellsArea.querySelector('.empty-state')) {
        const empty = document.createElement('div')
        empty.className = 'empty-state'
        empty.innerHTML = '<p>No cells yet. Add a cell to get started.</p>'
        cellsArea.appendChild(empty)
      }
    } else {
      cellsArea.querySelector('.empty-state')?.remove()
    }
  }

  store.on('change', renderCells)
  renderCells()

  container.appendChild(topbar)
  container.appendChild(cellsArea)

  return container
}

async function runAllCells() {
  const jsCells = store.state.cells.filter(c => c.type === 'javascript')
  for (const cell of jsCells) {
    await executeJSCell(cell.id, cell.content)
  }
}

function saveNotebook() {
  const data = {
    version: 2,
    cells: store.state.cells,
    datasets: store.state.datasets,
    savedAt: new Date().toISOString(),
  }
  const blob = new Blob([JSON.stringify(data, null, 2)], { type: 'application/json' })
  const url = URL.createObjectURL(blob)
  const a = document.createElement('a')
  a.href = url
  a.download = 'notebook.json'
  a.click()
  URL.revokeObjectURL(url)
}

function loadNotebook(file) {
  const reader = new FileReader()
  reader.onload = e => {
    try {
      const data = JSON.parse(e.target.result)
      if (!data.cells) throw new Error('Invalid notebook format')
      store.update(s => {
        // Datasets are keyed by name — merge saved datasets into current store.
        // Existing datasets with the same name are overwritten by the saved version.
        if (data.datasets && typeof data.datasets === 'object') {
          Object.assign(s.datasets, data.datasets)
        }
        s.cells = data.cells
        s.activeCell = null
      })
    } catch (err) {
      alert(`Failed to load notebook: ${err.message}`)
    }
  }
  reader.readAsText(file)
}
