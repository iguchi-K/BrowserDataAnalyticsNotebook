import { store } from '../store.js'
import { removeCell, moveCellUp, moveCellDown } from '../cells/cell-registry.js'
import { createTextCellView } from './text-cell-view.js'
import { createJSCellView } from './js-cell-view.js'
import { createTableCellView } from './table-cell-view.js'
import { createChartCellView } from './chart-cell-view.js'
import { createTFCellView } from './tf-cell-view.js'

const CELL_TYPE_LABELS = {
  text: 'Text',
  javascript: 'JS',
  table: 'Table',
  chart: 'Chart',
  tf: 'TF',
}

export function createCellView(cell) {
  const root = document.createElement('div')
  root.className = `cell-wrapper cell-type-${cell.type}`
  root.dataset.cellId = cell.id

  // ---- Toolbar ----
  const toolbar = document.createElement('div')
  toolbar.className = 'cell-toolbar'

  // Drag handle
  const dragHandle = document.createElement('span')
  dragHandle.className = 'drag-handle'
  dragHandle.title = 'ドラッグして並び替え'
  dragHandle.textContent = '⠿'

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
  } else if (cell.type === 'tf') {
    const view = createTFCellView(cell)
    body = view.wrapper
  }

  if (runCell) {
    const runBtn = document.createElement('button')
    runBtn.className = 'btn-run'
    runBtn.title = 'Run (Shift+Enter)'
    runBtn.textContent = '▶ Run'
    runBtn.addEventListener('click', runCell)
    actions.appendChild(runBtn)
  }

  if (editBtn) actions.appendChild(editBtn)

  // Collapse toggle
  let collapsed = false
  const collapseBtn = createActionBtn('▾', '折りたたむ', () => {
    collapsed = !collapsed
    collapseBtn.textContent = collapsed ? '▸' : '▾'
    collapseBtn.title = collapsed ? '展開する' : '折りたたむ'
    if (body) body.style.display = collapsed ? 'none' : ''
  })

  const deleteBtn = createActionBtn('✕', 'Delete cell', () => {
    if (confirm('Delete this cell?')) removeCell(cell.id)
  })
  deleteBtn.className += ' btn-delete'

  actions.append(collapseBtn, deleteBtn)
  toolbar.append(dragHandle, typeLabel, actions)

  root.appendChild(toolbar)
  if (body) root.appendChild(body)

  root.addEventListener('click', () => {
    store.update(s => { s.activeCell = cell.id })
  })

  // ── Drag & Drop ────────────────────────────────────────────────────────────
  root.draggable = true

  dragHandle.addEventListener('mousedown', () => { root.draggable = true })

  root.addEventListener('dragstart', e => {
    e.dataTransfer.setData('text/plain', cell.id)
    e.dataTransfer.effectAllowed = 'move'
    setTimeout(() => root.classList.add('dragging'), 0)
  })

  root.addEventListener('dragend', () => {
    root.classList.remove('dragging')
    document.querySelectorAll('.drag-over').forEach(el => el.classList.remove('drag-over'))
  })

  root.addEventListener('dragover', e => {
    e.preventDefault()
    e.dataTransfer.dropEffect = 'move'
    document.querySelectorAll('.drag-over').forEach(el => el.classList.remove('drag-over'))
    root.classList.add('drag-over')
  })

  root.addEventListener('dragleave', e => {
    if (!root.contains(e.relatedTarget)) root.classList.remove('drag-over')
  })

  root.addEventListener('drop', e => {
    e.preventDefault()
    root.classList.remove('drag-over')
    const fromId = e.dataTransfer.getData('text/plain')
    if (!fromId || fromId === cell.id) return
    store.update(s => {
      const fromIdx = s.cells.findIndex(c => c.id === fromId)
      const toIdx   = s.cells.findIndex(c => c.id === cell.id)
      if (fromIdx === -1 || toIdx === -1) return
      const [moved] = s.cells.splice(fromIdx, 1)
      s.cells.splice(toIdx, 0, moved)
    })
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
