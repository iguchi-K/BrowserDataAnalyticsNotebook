import { store } from '../store.js'

export function createCell(type, content = '') {
  const defaults = {
    text: { content: '## 新しいテキストセル\n\nここにメモや説明を書いてください。' },
    javascript: { content: '// Write JavaScript here\n// Access datasets via: datasets\n// Use utils.preview(data) etc.\nreturn datasets' },
    table: { content: { datasetId: null, searchQuery: '', sortCol: null, sortDir: 'asc', filterQuery: '' } },
    chart: { content: { datasetId: null, chartType: 'bar', xCol: null, yCols: [], title: '' } },
    tf: { content: { datasetId: null, task: 'regression', algorithm: 'dnn', featureCols: [], targetCol: null, timeseriesCol: null, forecastSteps: 5, epochs: 100, learningRate: 0.001, windowSize: 5, numClusters: 3, maxIter: 100, anomalyThreshold: 2 } },
  }
  const id = crypto.randomUUID()
  const cell = {
    id,
    type,
    content: content || (defaults[type]?.content ?? ''),
    output: null,
    error: null,
    running: false,
  }
  return cell
}

export function addCell(type, afterId = null) {
  const cell = createCell(type)
  store.update(s => {
    if (afterId === null) {
      s.cells.push(cell)
    } else {
      const idx = s.cells.findIndex(c => c.id === afterId)
      s.cells.splice(idx + 1, 0, cell)
    }
    s.activeCell = cell.id
  })
  return cell
}

export function removeCell(id) {
  store.update(s => {
    s.cells = s.cells.filter(c => c.id !== id)
    if (s.activeCell === id) s.activeCell = null
  })
}

export function moveCellUp(id) {
  store.update(s => {
    const idx = s.cells.findIndex(c => c.id === id)
    if (idx > 0) {
      const tmp = s.cells[idx - 1]
      s.cells[idx - 1] = s.cells[idx]
      s.cells[idx] = tmp
    }
  })
}

export function moveCellDown(id) {
  store.update(s => {
    const idx = s.cells.findIndex(c => c.id === id)
    if (idx < s.cells.length - 1) {
      const tmp = s.cells[idx + 1]
      s.cells[idx + 1] = s.cells[idx]
      s.cells[idx] = tmp
    }
  })
}

export function updateCellContent(id, content) {
  store.update(s => {
    const cell = s.cells.find(c => c.id === id)
    if (cell) cell.content = content
  })
}

export function setCellOutput(id, output, error = null) {
  store.update(s => {
    const cell = s.cells.find(c => c.id === id)
    if (cell) {
      cell.output = output
      cell.error = error
      cell.running = false
    }
  })
}
