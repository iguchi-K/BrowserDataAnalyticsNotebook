import { store } from '../store.js'
import { removeCell, moveCellUp, moveCellDown } from '../cells/cell-registry.js'
import { createTextCellView } from './text-cell-view.js'
import { createJSCellView } from './js-cell-view.js'
import { createTableCellView } from './table-cell-view.js'
import { createChartCellView } from './chart-cell-view.js'
import { executeJSCell } from '../cells/js-executor.js'

const CELL_TYPE_LABELS = {
  text: 'Text',
  javascript: 'JS',
  table: 'Table',
  chart: 'Chart',
}

export function createCellView(cell) {
  const root = document.createElement('div')
  root.className = `cell-wrapper cell-type-${cell.type}`
  root.dataset.cellId = cell.id

  // ---- Toolbar ----
  const toolbar = document.createElement('div')
  toolbar.className = 'cell-toolbar'

  const typeLabel = document.createElement('span')
  typeLabel.className = 'cell-type-label'
  typeLabel.textContent = CELL_TYPE_LABELS[cell.type] || cell.type

  const actions = document.createElement('div')
  actions.className = 'cell-actions'

  let runCell = null

  // Build cell body
  let body, editBtn
  if (cell.type === 'text') {
    const view = createTextCellView(cell)
    body = view.wrapper
    editBtn = view.editBtn
    runCell = null // text cells don't run
  } else if (cell.type === 'javascript') {
    const view = createJSCellView(cell)
    body = view.wrapper
    runCell = view.runCell
  } else if (cell.type === 'table') {
    const view = createTableCellView(cell)
    body = view.wrapper
  } else if (cell.type === 'chart') {
    const view = createChartCellView(cell)
    body = view.wrapper
  }

  // Run button (JS cells)
  if (runCell) {
    const runBtn = document.createElement('button')
    runBtn.className = 'btn-run'
    runBtn.title = 'Run (Shift+Enter)'
    runBtn.textContent = '▶ Run'
    runBtn.addEventListener('click', runCell)
    actions.appendChild(runBtn)
  }

  if (editBtn) actions.appendChild(editBtn)

  // Move up/down
  const upBtn = createActionBtn('↑', 'Move up', () => moveCellUp(cell.id))
  const downBtn = createActionBtn('↓', 'Move down', () => moveCellDown(cell.id))
  const deleteBtn = createActionBtn('✕', 'Delete cell', () => {
    if (confirm('Delete this cell?')) removeCell(cell.id)
  })
  deleteBtn.className += ' btn-delete'

  actions.append(upBtn, downBtn, deleteBtn)
  toolbar.append(typeLabel, actions)

  root.appendChild(toolbar)
  if (body) root.appendChild(body)

  root.addEventListener('click', () => {
    store.update(s => { s.activeCell = cell.id })
  })

  return root
}

function createActionBtn(text, title, onClick) {
  const btn = document.createElement('button')
  btn.className = 'cell-action-btn'
  btn.title = title
  btn.textContent = text
  btn.addEventListener('click', e => { e.stopPropagation(); onClick() })
  return btn
}
