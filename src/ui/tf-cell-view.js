import { store } from '../store.js'
import { updateCellContent } from '../cells/cell-registry.js'
import {
  runTFRegression, runTFClassification, runTFTimeSeries,
  runTFClustering, runDBSCAN, runTFAnomalyDetection,
  predictTFRegression, predictTFClassification,
  predictTFTimeSeries, predictTFClustering, predictTFAnomalyDetection, predictDBSCAN,
} from '../cells/tf-runner.js'
import { renderTable, renderChartCell, renderScatterChart } from '../cells/output-renderer.js'
import Papa from 'papaparse'

const TASKS = [
  { value: 'regression',     label: '回帰（数値予測）' },
  { value: 'classification', label: '分類（カテゴリ予測）' },
  { value: 'timeseries',     label: '時系列予測' },
  { value: 'clustering',     label: 'クラスタリング' },
  { value: 'anomaly',        label: '異常検知' },
]

const TASK_ALGORITHMS = {
  regression:     [
    { value: 'dnn',           label: 'Dense Neural Network' },
    { value: 'linear',        label: '線形回帰' },
    { value: 'ridge',         label: 'Ridge回帰 (L2)' },
    { value: 'lasso',         label: 'Lasso回帰 (L1)' },
    { value: 'random_forest', label: 'ランダムフォレスト' },
    { value: 'knn',           label: 'K-最近傍 (K-NN)' },
    { value: 'decision_tree', label: '決定木' },
  ],
  classification: [
    { value: 'softmax_nn',    label: 'Softmax Neural Network' },
    { value: 'logistic',      label: 'ロジスティック回帰' },
    { value: 'random_forest', label: 'ランダムフォレスト' },
    { value: 'knn',           label: 'K-最近傍 (K-NN)' },
    { value: 'decision_tree', label: '決定木' },
  ],
  timeseries:     [
    { value: 'lstm',   label: 'LSTM' },
    { value: 'gru',    label: 'GRU' },
    { value: 'conv1d', label: 'Conv1D' },
  ],
  clustering:     [
    { value: 'kmeans', label: 'K-Means' },
    { value: 'dbscan', label: 'DBSCAN' },
  ],
  anomaly:        [{ value: 'autoencoder', label: 'Autoencoder' }],
}

export function createTFCellView(cell) {
  const wrapper = document.createElement('div')
  wrapper.className = 'cell cell-ml cell-tf'
  wrapper.dataset.cellId = cell.id

  if (typeof cell.content !== 'object' || cell.content === null) {
    cell.content = {
      datasetId: null, task: 'regression', algorithm: 'dnn',
      featureCols: [], targetCol: null,
      timeseriesCol: null, forecastSteps: 5, windowSize: 5,
      epochs: 100, learningRate: 0.001,
      numClusters: 3, maxIter: 100,
      anomalyThreshold: 2,
      knnK: 5, dbscanEps: 0.3, dbscanMinPts: 5,
    }
  }
  const config = cell.content

  // ── Controls ──────────────────────────────────────────────────────────────
  const controls = document.createElement('div')
  controls.className = 'cell-controls ml-controls'
  controls.addEventListener('click', e => e.stopPropagation())

  // ── Row 1: dataset / task / algorithm / hyperparams / train ───────────────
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

  const algoSelect = createSelect('アルゴリズム')
  algoSelect.className += ' algo-select'

  // Epochs (NN tasks)
  const epochLabel = document.createElement('label')
  epochLabel.className = 'ml-label'
  epochLabel.textContent = 'Epochs'
  const epochInput = document.createElement('input')
  epochInput.type = 'number'
  epochInput.className = 'ml-number-input'
  epochInput.min = 1; epochInput.max = 5000; epochInput.step = 10
  epochInput.value = config.epochs ?? 100

  // LR (NN tasks)
  const lrLabel = document.createElement('label')
  lrLabel.className = 'ml-label'
  lrLabel.textContent = 'LR'
  const lrInput = document.createElement('input')
  lrInput.type = 'number'
  lrInput.className = 'ml-number-input ml-lr-input'
  lrInput.min = 0.00001; lrInput.max = 1; lrInput.step = 0.0001
  lrInput.value = config.learningRate ?? 0.001

  // Max iterations (K-Means)
  const maxIterLabel = document.createElement('label')
  maxIterLabel.className = 'ml-label'
  maxIterLabel.textContent = 'Max Iter'
  const maxIterInput = document.createElement('input')
  maxIterInput.type = 'number'
  maxIterInput.className = 'ml-number-input'
  maxIterInput.min = 10; maxIterInput.max = 1000; maxIterInput.step = 10
  maxIterInput.value = config.maxIter ?? 100

  // K (K-NN)
  const knnKLabel = document.createElement('label')
  knnKLabel.className = 'ml-label'
  knnKLabel.textContent = 'K近傍数'
  const knnKInput = document.createElement('input')
  knnKInput.type = 'number'
  knnKInput.className = 'ml-number-input'
  knnKInput.min = 1; knnKInput.max = 100; knnKInput.step = 1
  knnKInput.value = config.knnK ?? 5

  // DBSCAN ε
  const dbscanEpsLabel = document.createElement('label')
  dbscanEpsLabel.className = 'ml-label'
  dbscanEpsLabel.textContent = 'ε半径'
  const dbscanEpsInput = document.createElement('input')
  dbscanEpsInput.type = 'number'
  dbscanEpsInput.className = 'ml-number-input'
  dbscanEpsInput.min = 0.01; dbscanEpsInput.max = 5; dbscanEpsInput.step = 0.05
  dbscanEpsInput.value = config.dbscanEps ?? 0.3

  // DBSCAN MinPts
  const dbscanMinPtsLabel = document.createElement('label')
  dbscanMinPtsLabel.className = 'ml-label'
  dbscanMinPtsLabel.textContent = 'MinPts'
  const dbscanMinPtsInput = document.createElement('input')
  dbscanMinPtsInput.type = 'number'
  dbscanMinPtsInput.className = 'ml-number-input'
  dbscanMinPtsInput.min = 2; dbscanMinPtsInput.max = 50; dbscanMinPtsInput.step = 1
  dbscanMinPtsInput.value = config.dbscanMinPts ?? 5

  const trainBtn = document.createElement('button')
  trainBtn.className = 'btn-run'
  trainBtn.textContent = '▶ Train'

  row1.append(dsSelect, taskSelect, algoSelect, epochLabel, epochInput, lrLabel, lrInput, maxIterLabel, maxIterInput, knnKLabel, knnKInput, dbscanEpsLabel, dbscanEpsInput, dbscanMinPtsLabel, dbscanMinPtsInput, trainBtn)

  // ── Row 2: column selectors ───────────────────────────────────────────────
  const row2 = document.createElement('div')
  row2.className = 'ml-controls-row'

  // Feature checkboxes (regression / classification / clustering / anomaly)
  const featureSection = document.createElement('div')
  featureSection.className = 'ml-col-section'
  const featureLabel = document.createElement('span')
  featureLabel.className = 'ml-label'
  featureLabel.textContent = '特徴量'
  const featureChecks = document.createElement('div')
  featureChecks.className = 'ml-col-checks'
  featureSection.append(featureLabel, featureChecks)

  // Target select (regression / classification)
  const targetSection = document.createElement('div')
  targetSection.className = 'ml-col-section'
  const targetLabel = document.createElement('span')
  targetLabel.className = 'ml-label'
  targetLabel.textContent = '予測対象'
  const targetSelect = createSelect('列を選択')
  targetSection.append(targetLabel, targetSelect)

  // Time series controls
  const tsSection = document.createElement('div')
  tsSection.className = 'ml-col-section'
  const tsLabel = document.createElement('span')
  tsLabel.className = 'ml-label'
  tsLabel.textContent = '時系列列'
  const tsColSelect = createSelect('列を選択')
  const stepsLabel = document.createElement('span')
  stepsLabel.className = 'ml-label'
  stepsLabel.textContent = 'ステップ数'
  const stepsInput = document.createElement('input')
  stepsInput.type = 'number'
  stepsInput.className = 'ml-number-input'
  stepsInput.min = 1; stepsInput.max = 50
  stepsInput.value = config.forecastSteps || 5
  const winLabel = document.createElement('span')
  winLabel.className = 'ml-label'
  winLabel.textContent = 'Window'
  const winInput = document.createElement('input')
  winInput.type = 'number'
  winInput.className = 'ml-number-input'
  winInput.min = 2; winInput.max = 50
  winInput.value = config.windowSize ?? 5
  tsSection.append(tsLabel, tsColSelect, stepsLabel, stepsInput, winLabel, winInput)

  // Clustering: k input
  const clusterSection = document.createElement('div')
  clusterSection.className = 'ml-col-section'
  const kLabel = document.createElement('span')
  kLabel.className = 'ml-label'
  kLabel.textContent = 'クラスタ数 (k)'
  const kInput = document.createElement('input')
  kInput.type = 'number'
  kInput.className = 'ml-number-input'
  kInput.min = 2; kInput.max = 20
  kInput.value = config.numClusters ?? 3
  clusterSection.append(kLabel, kInput)

  // Anomaly: threshold sigma
  const anomalySection = document.createElement('div')
  anomalySection.className = 'ml-col-section'
  const sigmaLabel = document.createElement('span')
  sigmaLabel.className = 'ml-label'
  sigmaLabel.textContent = '閾値 (σ倍)'
  const sigmaInput = document.createElement('input')
  sigmaInput.type = 'number'
  sigmaInput.className = 'ml-number-input'
  sigmaInput.min = 0.5; sigmaInput.max = 10; sigmaInput.step = 0.5
  sigmaInput.value = config.anomalyThreshold ?? 2
  const sigmaHint = document.createElement('span')
  sigmaHint.className = 'ml-label'
  sigmaHint.style.color = 'var(--text-muted)'
  sigmaHint.textContent = '(平均 + σ×標準偏差 を超えたら異常)'
  anomalySection.append(sigmaLabel, sigmaInput, sigmaHint)

  row2.append(featureSection, targetSection, tsSection, clusterSection, anomalySection)

  // ── Output ────────────────────────────────────────────────────────────────
  const outputEl = document.createElement('div')
  outputEl.className = 'cell-output ml-output'

  // ── Helpers ───────────────────────────────────────────────────────────────
  function syncAlgoOptions(task) {
    const algos = TASK_ALGORITHMS[task] || []
    algoSelect.innerHTML = ''
    algos.forEach(a => {
      const opt = document.createElement('option')
      opt.value = a.value
      opt.textContent = a.label
      algoSelect.appendChild(opt)
    })
    if (config.algorithm && algos.find(a => a.value === config.algorithm)) {
      algoSelect.value = config.algorithm
    } else if (algos.length) {
      algoSelect.value = algos[0].value
    }
  }

  function updateHyperparamUI() {
    const algo = algoSelect.value
    const isTree    = algo === 'decision_tree'
    const isForest  = algo === 'random_forest'
    const isKNN     = algo === 'knn'
    const isKMeans  = algo === 'kmeans'
    const isDBSCAN  = algo === 'dbscan'

    epochLabel.textContent = isForest ? 'N Trees' : 'Epochs'

    const showEpoch = !isTree && !isKNN && !isKMeans && !isDBSCAN
    const showLR    = showEpoch && !isForest

    epochLabel.style.display        = showEpoch ? '' : 'none'
    epochInput.style.display        = showEpoch ? '' : 'none'
    lrLabel.style.display           = showLR    ? '' : 'none'
    lrInput.style.display           = showLR    ? '' : 'none'
    maxIterLabel.style.display      = isKMeans  ? '' : 'none'
    maxIterInput.style.display      = isKMeans  ? '' : 'none'
    knnKLabel.style.display         = isKNN     ? '' : 'none'
    knnKInput.style.display         = isKNN     ? '' : 'none'
    dbscanEpsLabel.style.display    = isDBSCAN  ? '' : 'none'
    dbscanEpsInput.style.display    = isDBSCAN  ? '' : 'none'
    dbscanMinPtsLabel.style.display = isDBSCAN  ? '' : 'none'
    dbscanMinPtsInput.style.display = isDBSCAN  ? '' : 'none'
  }

  function updateTaskUI() {
    const task = taskSelect.value
    const isCluster = task === 'clustering'
    const isTS = task === 'timeseries'

    // Row2 visibility
    featureSection.style.display = isTS ? 'none' : ''
    targetSection.style.display  = (task === 'regression' || task === 'classification') ? '' : 'none'
    tsSection.style.display      = isTS ? '' : 'none'
    clusterSection.style.display = isCluster ? '' : 'none'
    anomalySection.style.display = task === 'anomaly' ? '' : 'none'

    syncAlgoOptions(task)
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
    config.featureCols = []; config.targetCol = null; config.timeseriesCol = null
    populateColumns()
  })

  taskSelect.addEventListener('change', () => {
    config.task = taskSelect.value
    updateTaskUI()
    populateColumns()
  })

  algoSelect.addEventListener('change', () => {
    config.algorithm = algoSelect.value
    updateHyperparamUI()
  })

  // ── Train ──────────────────────────────────────────────────────────────────
  trainBtn.addEventListener('click', async () => {
    const ds = config.datasetId ? store.state.datasets[config.datasetId] : null
    if (!ds) return showError(outputEl, 'データセットを選択してください')

    const task = taskSelect.value
    config.task = task
    config.algorithm = algoSelect.value
    config.featureCols = [...featureChecks.querySelectorAll('input:checked')].map(c => c.value)
    config.targetCol = targetSelect.value || null
    config.timeseriesCol = tsColSelect.value || null
    config.forecastSteps = Math.max(1, Number(stepsInput.value) || 5)
    config.windowSize = Math.max(2, Number(winInput.value) || 5)
    config.epochs = Math.max(1, Number(epochInput.value) || 100)
    config.learningRate = Math.max(0.00001, Number(lrInput.value) || 0.001)
    config.numClusters = Math.max(2, Number(kInput.value) || 3)
    config.maxIter = Math.max(10, Number(maxIterInput.value) || 100)
    config.anomalyThreshold = Math.max(0.5, Number(sigmaInput.value) || 2)
    config.knnK = Math.max(1, Number(knnKInput.value) || 5)
    config.dbscanEps = Math.max(0.01, Number(dbscanEpsInput.value) || 0.3)
    config.dbscanMinPts = Math.max(2, Number(dbscanMinPtsInput.value) || 5)
    updateCellContent(cell.id, { ...config })

    if (task === 'timeseries' && !config.timeseriesCol) return showError(outputEl, '時系列列を選択してください')
    if (task !== 'timeseries' && task !== 'clustering' && task !== 'anomaly' && (!config.featureCols.length || !config.targetCol)) {
      return showError(outputEl, '特徴量と予測対象の列を選択してください')
    }
    if ((task === 'clustering' || task === 'anomaly') && !config.featureCols.length) {
      return showError(outputEl, '特徴量を選択してください')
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

    function onProgress({ epoch, epochs, iter, maxIter, loss, acc }) {
      if (epoch != null) {
        const pct = Math.round((epoch / epochs) * 100)
        progressFill.style.width = pct + '%'
        let txt = `Epoch ${epoch} / ${epochs}  |  Loss: ${loss?.toFixed(6)}`
        if (acc != null) txt += `  |  Acc: ${(acc * 100).toFixed(1)}%`
        progressText.textContent = txt
      } else if (iter != null) {
        const pct = Math.round((iter / maxIter) * 100)
        progressFill.style.width = pct + '%'
        progressText.textContent = `Iteration ${iter} / ${maxIter}`
      }
    }

    try {
      let result
      if (task === 'regression') {
        result = await runTFRegression(ds.data, config.featureCols, config.targetCol, config.epochs, config.learningRate, config.algorithm, config.knnK, onProgress)
      } else if (task === 'classification') {
        result = await runTFClassification(ds.data, config.featureCols, config.targetCol, config.epochs, config.learningRate, config.algorithm, config.knnK, onProgress)
      } else if (task === 'timeseries') {
        result = await runTFTimeSeries(ds.data, config.timeseriesCol, config.forecastSteps, config.epochs, config.learningRate, config.windowSize, config.algorithm, onProgress)
      } else if (task === 'clustering') {
        if (config.algorithm === 'dbscan') {
          result = await runDBSCAN(ds.data, config.featureCols, config.dbscanEps, config.dbscanMinPts)
        } else {
          result = await runTFClustering(ds.data, config.featureCols, config.numClusters, config.maxIter, onProgress)
        }
      } else if (task === 'anomaly') {
        result = await runTFAnomalyDetection(ds.data, config.featureCols, config.epochs, config.learningRate, config.anomalyThreshold, onProgress)
      }
      renderTFResult(outputEl, result, cell.id)
      renderTFInferenceSection(outputEl, result)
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

  // Used algorithm badge
  const algoBadge = document.createElement('div')
  algoBadge.className = 'tf-algo-badge'
  algoBadge.textContent = `アルゴリズム: ${result.algorithm}`
  container.appendChild(algoBadge)

  // Metrics
  const metricsEl = document.createElement('div')
  metricsEl.className = 'ml-metrics'
  const m = result.metrics
  const metricItems = [
    m.epochs     ? { label: 'Epochs',     value: m.epochs } : null,
    m.finalLoss  ? { label: 'Final Loss', value: m.finalLoss } : null,
    m.rmse       ? { label: 'RMSE',       value: m.rmse } : null,
    m.mae        ? { label: 'MAE',        value: m.mae  } : null,
    m.accuracy   != null ? { label: 'Accuracy', value: `${m.accuracy}%` } : null,
    m.nTrees     != null ? { label: 'N Trees',    value: m.nTrees } : null,
    m.k          != null ? { label: 'K',          value: m.k } : null,
    m.inertia    != null ? { label: 'Inertia',    value: m.inertia } : null,
    m.clusterCount != null ? { label: 'クラスタ数', value: m.clusterCount } : null,
    m.noiseCount   != null ? { label: 'ノイズ点数', value: m.noiseCount } : null,
    m.threshold  != null ? { label: '異常閾値', value: m.threshold } : null,
    m.anomalyCount != null ? { label: '異常件数', value: m.anomalyCount } : null,
    m.normalCount  != null ? { label: '正常件数', value: m.normalCount } : null,
  ].filter(Boolean)

  metricItems.forEach(({ label, value }) => {
    const chip = document.createElement('span')
    chip.className = 'ml-metric-chip'
    chip.innerHTML = `<span class="ml-metric-label">${label}</span><span class="ml-metric-value">${value}</span>`
    metricsEl.appendChild(chip)
  })
  container.appendChild(metricsEl)

  // Loss curve (NN tasks)
  if (result.lossHistory?.length > 1) {
    const lossData = result.lossHistory.map((v, i) => ({ epoch: i + 1, loss: Math.round(v * 1e6) / 1e6 }))
    const canvas = document.createElement('canvas')
    canvas.className = 'tf-loss-canvas'
    container.appendChild(canvas)
    renderChartCell(canvas, { data: lossData, chartType: 'line', xCol: 'epoch', yCols: ['loss'], title: '学習 Loss 曲線' }, cellId + '-loss')
  }

  // ── Regression ──────────────────────────────────────────────────────────
  if (result.task === 'regression') {
    container.appendChild(renderTable(result.predictions.slice(0, 50).map(p => ({
      actual: p.actual, predicted: p.predicted, error: p.error,
    }))))
    const canvas = document.createElement('canvas')
    container.appendChild(canvas)
    renderChartCell(canvas, {
      data: result.predictions.slice(0, 50).map((p, i) => ({ index: i + 1, actual: p.actual, predicted: p.predicted })),
      chartType: 'line', xCol: 'index', yCols: ['actual', 'predicted'],
      title: `実測 vs 予測（${result.targetCol}）`,
    }, cellId + '-chart')
  }

  // ── Classification ──────────────────────────────────────────────────────
  if (result.task === 'classification') {
    container.appendChild(renderTable(result.predictions.slice(0, 50)))
    const classAccData = result.classes.map(cls => {
      const rows = result.predictions.filter(p => p.actual === cls)
      return { class: cls, accuracy: Math.round((rows.filter(p => p.correct).length / rows.length) * 10000) / 100 }
    })
    const canvas = document.createElement('canvas')
    container.appendChild(canvas)
    renderChartCell(canvas, { data: classAccData, chartType: 'bar', xCol: 'class', yCols: ['accuracy'], title: 'クラス別精度（%）' }, cellId + '-chart')
  }

  // ── Time series ─────────────────────────────────────────────────────────
  if (result.task === 'timeseries') {
    container.appendChild(renderTable(result.forecast))
    const canvas = document.createElement('canvas')
    container.appendChild(canvas)
    renderChartCell(canvas, { data: result.chartData, chartType: 'line', xCol: 'step', yCols: ['value'], title: `時系列予測（${result.col}）` }, cellId + '-chart')
  }

  // ── Clustering ──────────────────────────────────────────────────────────
  if (result.task === 'clustering') {
    const tableData = result.data.map((r, i) => ({ ...r, cluster: result.assignments[i] }))
    container.appendChild(renderTable(tableData))

    const xCol = result.featureCols[0]
    const yCol = result.featureCols[1]
    const canvas = document.createElement('canvas')
    container.appendChild(canvas)
    renderScatterChart(canvas, tableData, xCol, yCol, 'cluster', `クラスタリング結果（${xCol} vs ${yCol}）`, cellId + '-scatter')

    // Cluster size summary
    const sizes = {}
    result.assignments.forEach(c => { sizes[c] = (sizes[c] || 0) + 1 })
    const sizeData = Object.entries(sizes).map(([c, n]) => ({ cluster: `Cluster ${c}`, count: n }))
    const cvs2 = document.createElement('canvas')
    container.appendChild(cvs2)
    renderChartCell(cvs2, { data: sizeData, chartType: 'bar', xCol: 'cluster', yCols: ['count'], title: 'クラスタごとのデータ件数' }, cellId + '-sizes')
  }

  // ── Anomaly Detection ───────────────────────────────────────────────────
  if (result.task === 'anomaly') {
    container.appendChild(renderTable(result.results))

    const errData = result.errorArr.map((e, i) => ({
      index: i + 1,
      recon_error: Math.round(e * 1e6) / 1e6,
    }))
    const canvas = document.createElement('canvas')
    container.appendChild(canvas)
    renderChartCell(canvas, {
      data: errData, chartType: 'bar', xCol: 'index', yCols: ['recon_error'],
      title: `再構成誤差（閾値: ${result.metrics.threshold}）`,
    }, cellId + '-chart')
  }
}

// ── Inference section ────────────────────────────────────────────────────

function renderTFInferenceSection(container, trainedResult) {
  const task = trainedResult.task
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
      opt.value = ds.name; opt.textContent = ds.name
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

  // Determine which training columns need mapping
  const trainCols = task === 'timeseries'
    ? [trainedResult.col]
    : (trainedResult.featureCols || [])

  function buildMapping() {
    mappingArea.innerHTML = ''
    Object.keys(colSelects).forEach(k => delete colSelects[k])
    const ds = store.state.datasets[dsSelect.value]
    if (!ds) return

    const mappingLabel = document.createElement('div')
    mappingLabel.className = 'ml-mapping-label'
    mappingLabel.textContent = task === 'timeseries'
      ? '時系列列のマッピング（学習時の列名 → 推論データの列名）'
      : '特徴量の列マッピング（学習時の列名 → 推論データの列名）'
    mappingArea.appendChild(mappingLabel)

    const grid = document.createElement('div')
    grid.className = 'ml-mapping-grid'
    trainCols.forEach(trainCol => {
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
        opt.value = col; opt.textContent = col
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
      if (!sel.value) return showError(resultArea, `列 "${trainCol}" のマッピングを選択してください`)
      mapping[trainCol] = sel.value
    }

    // Build remapped data (rename inference cols to training col names)
    const remapped = ds.data.map(r => {
      const row = { ...r }
      for (const [trainCol, inferCol] of Object.entries(mapping)) {
        if (trainCol !== inferCol) row[trainCol] = r[inferCol]
      }
      return row
    })

    let rows
    try {
      if (task === 'regression') {
        const preds = predictTFRegression(trainedResult, remapped)
        rows = preds.map((r, i) => {
          const out = { ...ds.data[i] }
          const key = Object.keys(r).find(k => k.startsWith('predicted_'))
          if (key) out[key] = r[key]
          return out
        })
      } else if (task === 'classification') {
        const preds = predictTFClassification(trainedResult, remapped)
        rows = preds.map((r, i) => {
          const out = { ...ds.data[i] }
          const key = Object.keys(r).find(k => k.startsWith('predicted_'))
          if (key) out[key] = r[key]
          return out
        })
      } else if (task === 'timeseries') {
        rows = predictTFTimeSeries(trainedResult, remapped)
      } else if (task === 'clustering') {
        const preds = trainedResult._dbscan
          ? predictDBSCAN(trainedResult, remapped)
          : predictTFClustering(trainedResult, remapped)
        rows = preds.map((r, i) => ({ ...ds.data[i], predicted_cluster: r.predicted_cluster }))
      } else if (task === 'anomaly') {
        const preds = predictTFAnomalyDetection(trainedResult, remapped)
        rows = preds.map((r, i) => ({
          ...ds.data[i],
          recon_error: r.recon_error,
          status: r.status,
        }))
      }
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
  a.href = url; a.download = filename; a.click()
  URL.revokeObjectURL(url)
}

function showError(container, msg) {
  const wrapper = document.createElement('div')
  wrapper.className = 'output-error'
  const label = document.createElement('span')
  label.className = 'error-label'
  label.textContent = 'Error'
  const pre = document.createElement('pre')
  pre.textContent = msg
  wrapper.appendChild(label)
  wrapper.appendChild(pre)
  container.innerHTML = ''
  container.appendChild(wrapper)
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
  opt.value = ''; opt.textContent = `-- ${placeholder} --`
  sel.appendChild(opt)
  return sel
}
