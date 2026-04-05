import { Chart, registerables } from 'chart.js'

Chart.register(...registerables)

const chartInstances = new Map()

/**
 * Render cell output into the given container element
 */
export function renderOutput(container, output, error) {
  container.innerHTML = ''

  // Destroy old chart if exists
  const cellId = container.dataset.cellId
  if (cellId && chartInstances.has(cellId)) {
    chartInstances.get(cellId).destroy()
    chartInstances.delete(cellId)
  }

  if (error) {
    container.appendChild(renderError(error))
    if (output?.logs?.length) container.appendChild(renderLogs(output.logs))
    return
  }

  if (!output) return

  if (output.logs?.length) {
    container.appendChild(renderLogs(output.logs))
  }

  if (output.type === 'error') return

  const { value } = output
  if (value === undefined || value === null) return

  // Chart object from utils.plot()
  if (isChartSpec(value)) {
    const canvas = document.createElement('canvas')
    container.appendChild(canvas)
    const instance = buildChart(canvas, value)
    if (cellId) chartInstances.set(cellId, instance)
    container.appendChild(makePngDownloadBtn(canvas, value.options?.title))
    return
  }

  // Array of objects -> table
  if (Array.isArray(value) && value.length && typeof value[0] === 'object' && value[0] !== null) {
    container.appendChild(renderTable(value))
    return
  }

  // Array of primitives -> list
  if (Array.isArray(value)) {
    container.appendChild(renderPrimitiveArray(value))
    return
  }

  // Plain object
  if (typeof value === 'object') {
    container.appendChild(renderJSON(value))
    return
  }

  // Primitive
  const pre = document.createElement('pre')
  pre.className = 'output-primitive'
  pre.textContent = String(value)
  container.appendChild(pre)
}

function isChartSpec(val) {
  return val && typeof val === 'object' && val.__type === 'chart'
}

function buildChart(canvas, spec) {
  const { data, options = {} } = spec
  const chartType = options.type || 'bar'
  const xCol = options.x || (Array.isArray(data) && data.length ? Object.keys(data[0])[0] : null)
  const yCol = options.y || (Array.isArray(data) && data.length ? Object.keys(data[0])[1] : null)

  const labels = Array.isArray(data) ? data.map(r => r[xCol]) : []
  const values = Array.isArray(data) ? data.map(r => r[yCol]) : []

  return new Chart(canvas, {
    type: chartType,
    data: {
      labels,
      datasets: [{
        label: options.label || yCol || 'value',
        data: values,
        backgroundColor: generateColors(values.length, 0.7),
        borderColor: generateColors(values.length, 1),
        borderWidth: 1,
      }],
    },
    options: {
      responsive: true,
      plugins: {
        title: { display: !!options.title, text: options.title },
        legend: { display: chartType === 'pie' },
      },
    },
  })
}

function renderError(error) {
  const div = document.createElement('div')
  div.className = 'output-error'
  div.innerHTML = `<span class="error-label">Error</span><pre>${escapeHtml(error.message)}</pre>`
  return div
}

function renderLogs(logs) {
  const div = document.createElement('div')
  div.className = 'output-logs'
  logs.forEach(({ level, args }) => {
    const line = document.createElement('div')
    line.className = `log-line log-${level}`
    line.textContent = args.join(' ')
    div.appendChild(line)
  })
  return div
}

export function renderTable(data, opts = {}) {
  const { searchQuery = '', sortCol = null, sortDir = 'asc', limit = 500 } = opts
  const wrapper = document.createElement('div')
  wrapper.className = 'output-table-wrapper'

  let rows = data
  if (searchQuery) {
    const q = searchQuery.toLowerCase()
    rows = rows.filter(row =>
      Object.values(row).some(v => String(v).toLowerCase().includes(q))
    )
  }
  if (sortCol) {
    rows = [...rows].sort((a, b) => {
      const av = a[sortCol], bv = b[sortCol]
      if (av == null) return 1
      if (bv == null) return -1
      const cmp = av < bv ? -1 : av > bv ? 1 : 0
      return sortDir === 'asc' ? cmp : -cmp
    })
  }

  const total = rows.length
  rows = rows.slice(0, limit)

  const cols = data.length ? Object.keys(data[0]) : []
  const table = document.createElement('table')
  table.className = 'output-table'

  const thead = document.createElement('thead')
  const headerRow = document.createElement('tr')
  cols.forEach(col => {
    const th = document.createElement('th')
    th.textContent = col
    if (opts.onSort) {
      th.style.cursor = 'pointer'
      if (sortCol === col) th.classList.add(sortDir === 'asc' ? 'sort-asc' : 'sort-desc')
      th.addEventListener('click', () => opts.onSort(col))
    }
    headerRow.appendChild(th)
  })
  thead.appendChild(headerRow)
  table.appendChild(thead)

  const tbody = document.createElement('tbody')
  rows.forEach(row => {
    const tr = document.createElement('tr')
    cols.forEach(col => {
      const td = document.createElement('td')
      const val = row[col]
      td.textContent = val == null ? '' : String(val)
      tr.appendChild(td)
    })
    tbody.appendChild(tr)
  })
  table.appendChild(tbody)
  wrapper.appendChild(table)

  if (total > limit) {
    const note = document.createElement('div')
    note.className = 'table-truncate-note'
    note.textContent = `${total} 行中 ${limit} 行を表示`
    wrapper.appendChild(note)
  }

  return wrapper
}

export function destroyChart(cellId) {
  if (cellId && chartInstances.has(cellId)) {
    chartInstances.get(cellId).destroy()
    chartInstances.delete(cellId)
  }
}

export function renderChartCell(canvas, config, cellId) {
  destroyChart(cellId)
  const { data, chartType, xCol, yCols, title } = config
  if (!data || !data.length || !xCol || !yCols.length) return null

  // Pie: aggregate by xCol
  let plotData = data
  if (chartType === 'pie') {
    const agg = {}
    data.forEach(r => {
      const key = String(r[xCol] ?? '(空)')
      agg[key] = (agg[key] ?? 0) + Number(r[yCols[0]] ?? 0)
    })
    plotData = Object.entries(agg).map(([k, v]) => ({ [xCol]: k, [yCols[0]]: v }))
  }

  const labels = plotData.map(r => r[xCol])
  const palette = generateColors(Math.max(yCols.length, plotData.length, 10), 1)
  const paletteAlpha = generateColors(Math.max(yCols.length, plotData.length, 10), 0.7)

  const datasets = chartType === 'pie'
    ? [{
        label: yCols[0],
        data: plotData.map(r => r[yCols[0]]),
        backgroundColor: paletteAlpha.slice(0, plotData.length),
        borderColor: palette.slice(0, plotData.length),
        borderWidth: 1,
      }]
    : yCols.map((col, i) => ({
        label: col,
        data: plotData.map(r => r[col]),
        backgroundColor: paletteAlpha[i % paletteAlpha.length],
        borderColor: palette[i % palette.length],
        borderWidth: 2,
        pointRadius: chartType === 'line' ? 2 : undefined,
        fill: false,
        tension: chartType === 'line' ? 0.3 : undefined,
      }))

  const instance = new Chart(canvas, {
    type: chartType,
    data: { labels, datasets },
    options: {
      responsive: true,
      plugins: {
        title: { display: !!title, text: title },
        legend: { display: true },
      },
    },
  })

  if (cellId) chartInstances.set(cellId, instance)
  // Insert PNG download button right after the canvas
  canvas.insertAdjacentElement('afterend', makePngDownloadBtn(canvas, title))
  return instance
}

export function renderScatterChart(canvas, data, xCol, yCol, groupCol, title, cellId) {
  if (cellId && chartInstances.has(cellId)) {
    chartInstances.get(cellId).destroy()
    chartInstances.delete(cellId)
  }
  const groups = [...new Set(data.map(r => r[groupCol]))]
  const palette = generateColors(groups.length, 0.75)
  const paletteBorder = generateColors(groups.length, 1)

  const datasets = groups.map((g, i) => ({
    label: String(g),
    data: data.filter(r => r[groupCol] === g).map(r => ({ x: r[xCol], y: r[yCol] })),
    backgroundColor: palette[i % palette.length],
    borderColor: paletteBorder[i % paletteBorder.length],
    pointRadius: 5,
    pointHoverRadius: 7,
  }))

  const instance = new Chart(canvas, {
    type: 'scatter',
    data: { datasets },
    options: {
      responsive: true,
      plugins: {
        title: { display: !!title, text: title },
        legend: { display: true },
      },
      scales: {
        x: { title: { display: true, text: xCol } },
        y: { title: { display: true, text: yCol } },
      },
    },
  })
  if (cellId) chartInstances.set(cellId, instance)
  canvas.insertAdjacentElement('afterend', makePngDownloadBtn(canvas, title))
  return instance
}

function makePngDownloadBtn(canvas, title) {
  const btn = document.createElement('button')
  btn.className = 'btn-download btn-png-download'
  btn.textContent = '🖼 PNG で保存'
  btn.addEventListener('click', () => {
    const url = canvas.toDataURL('image/png')
    const a = document.createElement('a')
    a.href = url
    a.download = `${title || 'chart'}.png`
    a.click()
  })
  return btn
}

function renderPrimitiveArray(arr) {
  const pre = document.createElement('pre')
  pre.className = 'output-primitive'
  pre.textContent = JSON.stringify(arr, null, 2)
  return pre
}

function renderJSON(obj) {
  const pre = document.createElement('pre')
  pre.className = 'output-json'
  pre.textContent = JSON.stringify(obj, null, 2)
  return pre
}

function generateColors(n, alpha) {
  const palette = [
    `rgba(99,102,241,${alpha})`,
    `rgba(16,185,129,${alpha})`,
    `rgba(245,158,11,${alpha})`,
    `rgba(239,68,68,${alpha})`,
    `rgba(59,130,246,${alpha})`,
    `rgba(168,85,247,${alpha})`,
    `rgba(236,72,153,${alpha})`,
    `rgba(20,184,166,${alpha})`,
    `rgba(251,146,60,${alpha})`,
    `rgba(132,204,22,${alpha})`,
  ]
  return Array.from({ length: n }, (_, i) => palette[i % palette.length])
}

function escapeHtml(str) {
  return String(str).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
}
