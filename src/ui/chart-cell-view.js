import { store } from '../store.js'
import { renderChartCell } from '../cells/output-renderer.js'
import { updateCellContent } from '../cells/cell-registry.js'

export function createChartCellView(cell) {
  const wrapper = document.createElement('div')
  wrapper.className = 'cell cell-chart'
  wrapper.dataset.cellId = cell.id

  if (typeof cell.content !== 'object' || cell.content === null) {
    cell.content = { datasetId: null, chartType: 'bar', xCol: null, yCols: [], title: '' }
  }
  const config = cell.content

  // --- Controls ---
  const controls = document.createElement('div')
  controls.className = 'cell-controls chart-controls'

  const dsSelect = createSelect('Dataset')
  const chartTypeSelect = createSelect('Chart Type')
  ;['bar', 'line', 'pie'].forEach(t => {
    const opt = document.createElement('option')
    opt.value = t
    opt.textContent = t.charAt(0).toUpperCase() + t.slice(1)
    chartTypeSelect.appendChild(opt)
  })
  chartTypeSelect.value = config.chartType || 'bar'

  const xSelect = createSelect('X Axis')
  const yCheckContainer = document.createElement('div')
  yCheckContainer.className = 'y-col-checks'

  const titleInput = document.createElement('input')
  titleInput.type = 'text'
  titleInput.placeholder = 'Chart title (optional)'
  titleInput.className = 'control-title-input'
  titleInput.value = config.title || ''

  const renderBtn = document.createElement('button')
  renderBtn.className = 'btn-run'
  renderBtn.textContent = '▶ Render'

  function populateDsSelect() {
    const currentDsId = dsSelect.value
    dsSelect.innerHTML = '<option value="">-- Dataset --</option>'
    Object.values(store.state.datasets).forEach(ds => {
      const opt = document.createElement('option')
      opt.value = ds.name
      opt.textContent = ds.name
      dsSelect.appendChild(opt)
    })
    if (config.datasetId) dsSelect.value = config.datasetId
    else if (currentDsId) dsSelect.value = currentDsId
    populateColumns()
  }

  function populateColumns() {
    xSelect.innerHTML = '<option value="">-- X Col --</option>'
    yCheckContainer.innerHTML = ''
    const ds = store.state.datasets[config.datasetId]
    if (!ds) return
    ds.columns.forEach(col => {
      const opt = document.createElement('option')
      opt.value = col
      opt.textContent = col
      xSelect.appendChild(opt)

      const label = document.createElement('label')
      label.className = 'y-col-label'
      const cb = document.createElement('input')
      cb.type = 'checkbox'
      cb.value = col
      cb.checked = config.yCols?.includes(col)
      label.appendChild(cb)
      label.append(' ' + col)
      yCheckContainer.appendChild(label)
    })
    if (config.xCol) xSelect.value = config.xCol
  }

  populateDsSelect()
  store.on('change', () => {
    // Re-sync if cell.content was replaced externally (e.g. initial setup in main.js)
    if (cell.content !== config) {
      Object.assign(config, cell.content)
      cell.content = config
    }
    populateDsSelect()
  })

  dsSelect.addEventListener('change', () => {
    config.datasetId = dsSelect.value || null
    config.xCol = null
    config.yCols = []
    populateColumns()
  })

  xSelect.addEventListener('change', () => {
    config.xCol = xSelect.value || null
  })

  chartTypeSelect.addEventListener('change', () => {
    config.chartType = chartTypeSelect.value
  })

  titleInput.addEventListener('input', () => {
    config.title = titleInput.value
  })

  const canvasWrapper = document.createElement('div')
  canvasWrapper.className = 'chart-canvas-wrapper'

  renderBtn.addEventListener('click', () => {
    const checked = [...yCheckContainer.querySelectorAll('input[type=checkbox]:checked')]
    config.yCols = checked.map(cb => cb.value)
    config.xCol = xSelect.value || null
    config.chartType = chartTypeSelect.value
    config.title = titleInput.value
    updateCellContent(cell.id, { ...config })
    drawChart()
  })

  function drawChart() {
    canvasWrapper.innerHTML = ''
    const ds = config.datasetId ? store.state.datasets[config.datasetId] : null
    if (!ds || !config.xCol || !config.yCols.length) {
      canvasWrapper.innerHTML = '<div class="output-empty">Configure chart settings and click Render</div>'
      return
    }
    const canvas = document.createElement('canvas')
    canvasWrapper.appendChild(canvas)
    renderChartCell(canvas, { data: ds.data, ...config }, cell.id)
  }

  drawChart()

  // Layout
  const row1 = document.createElement('div')
  row1.className = 'chart-controls-row'

  const xLabel = document.createElement('label')
  xLabel.className = 'control-label'
  xLabel.textContent = 'X Axis'
  const yLabel = document.createElement('label')
  yLabel.className = 'control-label'
  yLabel.textContent = 'Y Axes'

  row1.append(dsSelect, chartTypeSelect, titleInput, renderBtn)
  const row2 = document.createElement('div')
  row2.className = 'chart-controls-row'
  row2.append(xLabel, xSelect, yLabel, yCheckContainer)

  controls.append(row1, row2)
  controls.addEventListener('click', e => e.stopPropagation())
  wrapper.appendChild(controls)
  wrapper.appendChild(canvasWrapper)

  return { wrapper }
}

function createSelect(placeholder) {
  const sel = document.createElement('select')
  sel.className = 'control-select'
  const opt = document.createElement('option')
  opt.value = ''
  opt.textContent = `-- ${placeholder} --`
  sel.appendChild(opt)
  return sel
}
