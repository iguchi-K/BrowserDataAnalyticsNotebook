import { store } from '../store.js'
import { updateCellContent } from '../cells/cell-registry.js'
import {
  runTFRegression, runTFClassification, runTFTimeSeries,
  predictTFRegression, predictTFClassification,
} from '../cells/tf-runner.js'
import { renderTable, renderChartCell } from '../cells/output-renderer.js'
import Papa from 'papaparse'

const TASKS = [
  { value: 'regression',     label: '回帰（数値予測）' },
  { value: 'classification', label: '分類（カテゴリ予測）' },
  { value: 'timeseries',     label: '時系列予測（LSTM）' },
]

export function createTFCellView(cell) {
  const wrapper = document.createElement('div')
  wrapper.className = 'cell cell-ml cell-tf'
  wrapper.dataset.cellId = cell.id

  if (typeof cell.content !== 'object' || cell.content === null) {
    cell.content = {
      datasetId: null, task: 'regression',
      featureCols: [], targetCol: null,
      timeseriesCol: null, forecastSteps: 5,
      epochs: 100, learningRate: 0.001, windowSize: 5,
    }
  }
  const config = cell.content

  // ── Controls ──────────────────────────────────────────────────────────────
  const controls = document.createElement('div')
  controls.className = 'cell-controls ml-controls'
  controls.addEventListener('click', e => e.stopPropagation())

  // Row 1: dataset + task + hyperparams + train
  const row1 = document.createElement('div')
  row1.className = 'ml-controls-row'

  const dsSelect = createSelect('データセット')
  const taskSelect = createSelect('タスク')
  TASKS.forEach(t => {
    const opt = document.createElement('option')
    opt.value = t.value
    opt.textContent = t.label
    taskSelect.appendChild(opt)
  })
  taskSelect.value = config.task || 'regression'

  const epochLabel = document.createElement('label')
  epochLabel.className = 'ml-label'
  epochLabel.textContent = 'Epochs'
  const epochInput = document.createElement('input')
  epochInput.type = 'number'
  epochInput.className = 'ml-number-input'
  epochInput.min = 1
  epochInput.max = 5000
  epochInput.step = 10
  epochInput.value = config.epochs ?? 100

  const lrLabel = document.createElement('label')
  lrLabel.className = 'ml-label'
  lrLabel.textContent = 'Learning Rate'
  const lrInput = document.createElement('input')
  lrInput.type = 'number'
  lrInput.className = 'ml-number-input ml-lr-input'
  lrInput.min = 0.00001
  lrInput.max = 1
  lrInput.step = 0.0001
  lrInput.value = config.learningRate ?? 0.001

  const trainBtn = document.createElement('button')
  trainBtn.className = 'btn-run'
  trainBtn.textContent = '▶ Train'

  row1.append(dsSelect, taskSelect, epochLabel, epochInput, lrLabel, lrInput, trainBtn)

  // Row 2: column selectors
  const row2 = document.createElement('div')
  row2.className = 'ml-controls-row'

  const featureSection = document.createElement('div')
  featureSection.className = 'ml-col-section'
  const featureLabel = document.createElement('span')
  featureLabel.className = 'ml-label'
  featureLabel.textContent = '特徴量'
  const featureChecks = document.createElement('div')
  featureChecks.className = 'ml-col-checks'
  featureSection.append(featureLabel, featureChecks)

  const targetSection = document.createElement('div')
  targetSection.className = 'ml-col-section'
  const targetLabel = document.createElement('span')
  targetLabel.className = 'ml-label'
  targetLabel.textContent = '予測対象'
  const targetSelect = createSelect('列を選択')
  targetSection.append(targetLabel, targetSelect)

  const tsSection = document.createElement('div')
  tsSection.className = 'ml-col-section'
  const tsLabel = document.createElement('span')
  tsLabel.className = 'ml-label'
  tsLabel.textContent = '時系列列'
  const tsColSelect = createSelect('列を選択')
  const stepsLabel = document.createElement('span')
  stepsLabel.className = 'ml-label'
  stepsLabel.textContent = '予測ステップ数'
  const stepsInput = document.createElement('input')
  stepsInput.type = 'number'
  stepsInput.className = 'ml-number-input'
  stepsInput.min = 1
  stepsInput.max = 50
  stepsInput.value = config.forecastSteps || 5
  const winLabel = document.createElement('span')
  winLabel.className = 'ml-label'
  winLabel.textContent = 'Window'
  const winInput = document.createElement('input')
  winInput.type = 'number'
  winInput.className = 'ml-number-input'
  winInput.min = 2
  winInput.max = 50
  winInput.value = config.windowSize ?? 5
  tsSection.append(tsLabel, tsColSelect, stepsLabel, stepsInput, winLabel, winInput)

  row2.append(featureSection, targetSection, tsSection)

  // ── Output ────────────────────────────────────────────────────────────────
  const outputEl = document.createElement('div')
  outputEl.className = 'cell-output ml-output'

  // ── Column population ──────────────────────────────────────────────────────
  function updateTaskUI() {
    const task = taskSelect.value
    const isTS = task === 'timeseries'
    featureSection.style.display = isTS ? 'none' : ''
    targetSection.style.display  = isTS ? 'none' : ''
    tsSection.style.display      = isTS ? '' : 'none'
  }

  function populateDsSelect() {
    if (cell.content !== config) {
      Object.assign(config, cell.content)
      cell.content = config
    }
    const cur = dsSelect.value
    dsSelect.innerHTML = '<option value="">-- データセット --</option>'
    Object.values(store.state.datasets).forEach(ds => {
      const opt = document.createElement('option')
      opt.value = ds.name
      opt.textContent = ds.name
      dsSelect.appendChild(opt)
    })
    if (config.datasetId) dsSelect.value = config.datasetId
    else if (cur) dsSelect.value = cur
    populateColumns()
  }

  function populateColumns() {
    featureChecks.innerHTML = ''
    targetSelect.innerHTML = '<option value="">-- 列を選択 --</option>'
    tsColSelect.innerHTML  = '<option value="">-- 列を選択 --</option>'

    const ds = store.state.datasets[config.datasetId]
    if (!ds) return

    const task = taskSelect.value
    const numericCols = ds.columns.filter(col => isNumericColumn(ds.data, col))
    const targetCols = task === 'classification' ? ds.columns : numericCols

    numericCols.forEach(col => {
      const lbl = document.createElement('label')
      lbl.className = 'ml-col-label'
      const cb = document.createElement('input')
      cb.type = 'checkbox'
      cb.value = col
      cb.checked = config.featureCols?.includes(col)
      lbl.appendChild(cb)
      lbl.append(' ' + col)
      featureChecks.appendChild(lbl)

      const tsOpt = document.createElement('option')
      tsOpt.value = col
      tsOpt.textContent = col
      tsColSelect.appendChild(tsOpt)
    })

    targetCols.forEach(col => {
      const opt = document.createElement('option')
      opt.value = col
      opt.textContent = col
      targetSelect.appendChild(opt)
    })

    if (config.targetCol) targetSelect.value = config.targetCol
    if (config.timeseriesCol) tsColSelect.value = config.timeseriesCol
  }

  populateDsSelect()
  updateTaskUI()
  store.on('change', populateDsSelect)

  dsSelect.addEventListener('change', () => {
    config.datasetId = dsSelect.value || null
    config.featureCols = []
    config.targetCol = null
    config.timeseriesCol = null
    populateColumns()
  })

  taskSelect.addEventListener('change', () => {
    config.task = taskSelect.value
    updateTaskUI()
    populateColumns()
  })

  // ── Train ──────────────────────────────────────────────────────────────────
  trainBtn.addEventListener('click', async () => {
    const ds = config.datasetId ? store.state.datasets[config.datasetId] : null
    if (!ds) return showError(outputEl, 'データセットを選択してください')

    const task = taskSelect.value
    config.task = task
    config.epochs = Math.max(1, Number(epochInput.value) || 100)
    config.learningRate = Math.max(0.00001, Number(lrInput.value) || 0.001)
    config.featureCols = [...featureChecks.querySelectorAll('input:checked')].map(c => c.value)
    config.targetCol = targetSelect.value || null
    config.timeseriesCol = tsColSelect.value || null
    config.forecastSteps = Math.max(1, Number(stepsInput.value) || 5)
    config.windowSize = Math.max(2, Number(winInput.value) || 5)
    updateCellContent(cell.id, { ...config })

    if (task !== 'timeseries' && (!config.featureCols.length || !config.targetCol)) {
      return showError(outputEl, '特徴量と予測対象の列を選択してください')
    }
    if (task === 'timeseries' && !config.timeseriesCol) {
      return showError(outputEl, '時系列列を選択してください')
    }

    // Progress UI
    outputEl.innerHTML = ''
    const progressWrap = document.createElement('div')
    progressWrap.className = 'tf-progress-wrap'
    const progressText = document.createElement('div')
    progressText.className = 'tf-progress-text'
    progressText.textContent = 'Initializing…'
    const progressBar = document.createElement('div')
    progressBar.className = 'tf-progress-bar'
    const progressFill = document.createElement('div')
    progressFill.className = 'tf-progress-fill'
    progressBar.appendChild(progressFill)
    progressWrap.append(progressText, progressBar)
    outputEl.appendChild(progressWrap)
    trainBtn.disabled = true

    await new Promise(r => setTimeout(r, 20))

    function onProgress({ epoch, epochs, loss, acc }) {
      const pct = Math.round((epoch / epochs) * 100)
      progressFill.style.width = pct + '%'
      let txt = `Epoch ${epoch} / ${epochs}  |  Loss: ${loss?.toFixed(6)}`
      if (acc != null) txt += `  |  Acc: ${(acc * 100).toFixed(1)}%`
      progressText.textContent = txt
    }

    try {
      let result
      if (task === 'regression') {
        result = await runTFRegression(ds.data, config.featureCols, config.targetCol, config.epochs, config.learningRate, onProgress)
      } else if (task === 'classification') {
        result = await runTFClassification(ds.data, config.featureCols, config.targetCol, config.epochs, config.learningRate, onProgress)
      } else {
        result = await runTFTimeSeries(ds.data, config.timeseriesCol, config.forecastSteps, config.epochs, config.learningRate, config.windowSize, onProgress)
      }
      renderTFResult(outputEl, result, cell.id)
      if (result.task === 'regression' || result.task === 'classification') {
        renderTFInferenceSection(outputEl, result)
      }
    } catch (err) {
      showError(outputEl, err.message)
    } finally {
      trainBtn.disabled = false
    }
  })

  controls.append(row1, row2)
  wrapper.appendChild(controls)
  wrapper.appendChild(outputEl)
  return { wrapper }
}

// ── Result rendering ───────────────────────────────────────────────────────

function renderTFResult(container, result, cellId) {
  container.innerHTML = ''

  // Metrics
  const metricsEl = document.createElement('div')
  metricsEl.className = 'ml-metrics'
  const m = result.metrics
  const metricItems = [
    { label: 'Epochs', value: m.epochs },
    { label: 'Final Loss', value: m.finalLoss },
    result.task === 'regression'     ? { label: 'RMSE', value: m.rmse } : null,
    result.task === 'regression'     ? { label: 'MAE',  value: m.mae  } : null,
    result.task === 'classification' ? { label: 'Accuracy', value: `${m.accuracy}%` } : null,
  ].filter(Boolean)

  metricItems.forEach(({ label, value }) => {
    const chip = document.createElement('span')
    chip.className = 'ml-metric-chip'
    chip.innerHTML = `<span class="ml-metric-label">${label}</span><span class="ml-metric-value">${value}</span>`
    metricsEl.appendChild(chip)
  })
  container.appendChild(metricsEl)

  // Loss curve
  if (result.lossHistory?.length > 1) {
    const lossData = result.lossHistory.map((v, i) => ({ epoch: i + 1, loss: Math.round(v * 1e6) / 1e6 }))
    const canvas = document.createElement('canvas')
    canvas.className = 'tf-loss-canvas'
    container.appendChild(canvas)
    renderChartCell(canvas, {
      data: lossData,
      chartType: 'line',
      xCol: 'epoch',
      yCols: ['loss'],
      title: '学習Loss曲線',
    }, cellId + '-loss')
  }

  if (result.task === 'regression') {
    const tableData = result.predictions.slice(0, 50).map(p => ({
      actual: p.actual,
      predicted: p.predicted,
      error: p.error,
    }))
    container.appendChild(renderTable(tableData))

    const chartData = result.predictions.slice(0, 50).map((p, i) => ({
      index: i + 1,
      actual: p.actual,
      predicted: p.predicted,
    }))
    const canvas = document.createElement('canvas')
    container.appendChild(canvas)
    renderChartCell(canvas, {
      data: chartData,
      chartType: 'line',
      xCol: 'index',
      yCols: ['actual', 'predicted'],
      title: `実測 vs 予測（${result.targetCol}）`,
    }, cellId + '-chart')
  }

  if (result.task === 'classification') {
    container.appendChild(renderTable(result.predictions.slice(0, 50)))

    const classAccData = result.classes.map(cls => {
      const clsRows = result.predictions.filter(p => p.actual === cls)
      const correct = clsRows.filter(p => p.correct).length
      return { class: cls, accuracy: Math.round((correct / clsRows.length) * 10000) / 100 }
    })
    const canvas = document.createElement('canvas')
    container.appendChild(canvas)
    renderChartCell(canvas, {
      data: classAccData,
      chartType: 'bar',
      xCol: 'class',
      yCols: ['accuracy'],
      title: 'クラス別精度（%）',
    }, cellId + '-chart')
  }

  if (result.task === 'timeseries') {
    container.appendChild(renderTable(result.forecast))

    const canvas = document.createElement('canvas')
    container.appendChild(canvas)
    renderChartCell(canvas, {
      data: result.chartData,
      chartType: 'line',
      xCol: 'step',
      yCols: ['value'],
      title: `時系列予測（${result.col}）`,
    }, cellId + '-chart')
  }
}

// ── Inference section ────────────────────────────────────────────────────

function renderTFInferenceSection(container, trainedResult) {
  const section = document.createElement('div')
  section.className = 'ml-inference-section'

  const header = document.createElement('div')
  header.className = 'ml-inference-header'
  header.textContent = '推論'

  const dsRow = document.createElement('div')
  dsRow.className = 'ml-inference-controls'

  const dsSelect = createSelect('推論データセット')
  function refreshDsOptions() {
    const cur = dsSelect.value
    dsSelect.innerHTML = '<option value="">-- 推論データセット --</option>'
    Object.values(store.state.datasets).forEach(ds => {
      const opt = document.createElement('option')
      opt.value = ds.name
      opt.textContent = ds.name
      dsSelect.appendChild(opt)
    })
    if (cur) dsSelect.value = cur
  }
  refreshDsOptions()
  store.on('change', refreshDsOptions)
  dsRow.appendChild(dsSelect)

  const mappingArea = document.createElement('div')
  mappingArea.className = 'ml-mapping-area'
  const colSelects = {}

  function buildMapping() {
    mappingArea.innerHTML = ''
    const ds = store.state.datasets[dsSelect.value]
    if (!ds) return

    const mappingLabel = document.createElement('div')
    mappingLabel.className = 'ml-mapping-label'
    mappingLabel.textContent = '特徴量の列マッピング（学習時の列名 → 推論データの列名）'
    mappingArea.appendChild(mappingLabel)

    const grid = document.createElement('div')
    grid.className = 'ml-mapping-grid'

    trainedResult.featureCols.forEach(trainCol => {
      const row = document.createElement('div')
      row.className = 'ml-mapping-row'

      const fromLabel = document.createElement('span')
      fromLabel.className = 'ml-mapping-from'
      fromLabel.textContent = trainCol

      const arrow = document.createElement('span')
      arrow.className = 'ml-mapping-arrow'
      arrow.textContent = '→'

      const sel = createSelect('列を選択')
      ds.columns.forEach(col => {
        const opt = document.createElement('option')
        opt.value = col
        opt.textContent = col
        sel.appendChild(opt)
      })
      if (ds.columns.includes(trainCol)) sel.value = trainCol
      colSelects[trainCol] = sel

      row.append(fromLabel, arrow, sel)
      grid.appendChild(row)
    })
    mappingArea.appendChild(grid)
  }

  dsSelect.addEventListener('change', buildMapping)

  const runRow = document.createElement('div')
  runRow.className = 'ml-inference-controls'
  const runBtn = document.createElement('button')
  runBtn.className = 'btn-run'
  runBtn.textContent = '▶ 推論実行'
  runRow.appendChild(runBtn)

  const resultArea = document.createElement('div')
  resultArea.className = 'ml-inference-result'

  runBtn.addEventListener('click', () => {
    const ds = store.state.datasets[dsSelect.value]
    if (!ds) return showError(resultArea, 'データセットを選択してください')

    const mapping = {}
    for (const [trainCol, sel] of Object.entries(colSelects)) {
      if (!sel.value) return showError(resultArea, `特徴量 "${trainCol}" の列を選択してください`)
      mapping[trainCol] = sel.value
    }

    const remapped = ds.data.map(r => {
      const row = { ...r }
      for (const [trainCol, inferCol] of Object.entries(mapping)) {
        if (trainCol !== inferCol) row[trainCol] = r[inferCol]
      }
      return row
    })

    let rows
    try {
      if (trainedResult.task === 'regression') {
        rows = predictTFRegression(trainedResult.model, trainedResult.normStats, trainedResult.featureCols, trainedResult.targetCol, remapped)
      } else {
        rows = predictTFClassification(trainedResult.model, trainedResult.normStats, trainedResult.featureCols, trainedResult.targetCol, trainedResult.classes, remapped)
      }
      rows = rows.map((r, i) => {
        const out = { ...ds.data[i] }
        const predKey = Object.keys(r).find(k => k.startsWith('predicted_'))
        if (predKey) out[predKey] = r[predKey]
        return out
      })
    } catch (err) {
      return showError(resultArea, err.message)
    }

    resultArea.innerHTML = ''
    resultArea.appendChild(renderTable(rows))

    const dlBtn = document.createElement('button')
    dlBtn.className = 'btn-download'
    dlBtn.textContent = '💾 CSVダウンロード'
    dlBtn.addEventListener('click', () => downloadCSV(rows, `inference_${ds.name}.csv`))
    resultArea.appendChild(dlBtn)
  })

  section.append(header, dsRow, mappingArea, runRow, resultArea)
  container.appendChild(section)
}

function downloadCSV(rows, filename) {
  const csv = Papa.unparse(rows)
  const blob = new Blob([csv], { type: 'text/csv;charset=utf-8;' })
  const url = URL.createObjectURL(blob)
  const a = document.createElement('a')
  a.href = url
  a.download = filename
  a.click()
  URL.revokeObjectURL(url)
}

function showError(container, msg) {
  container.innerHTML = `<div class="output-error"><span class="error-label">Error</span><pre>${msg}</pre></div>`
}

function isNumericColumn(data, col) {
  const values = data.map(r => r[col]).filter(v => v != null && v !== '')
  if (!values.length) return false
  return values.filter(v => !isNaN(Number(v))).length / values.length >= 0.8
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
