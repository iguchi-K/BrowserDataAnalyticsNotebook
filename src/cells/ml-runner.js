import * as brain from 'brain.js'

// ── Normalization helpers ──────────────────────────────────────────────────

function calcStats(values) {
  const nums = values.map(Number).filter(v => !isNaN(v))
  const min = Math.min(...nums)
  const max = Math.max(...nums)
  return { min, max }
}

function normalize(v, min, max) {
  return max === min ? 0 : (Number(v) - min) / (max - min)
}

function denormalize(v, min, max) {
  return v * (max - min) + min
}

function buildNormStats(data, cols) {
  const stats = {}
  cols.forEach(col => {
    stats[col] = calcStats(data.map(r => r[col]))
  })
  return stats
}

// ── Classification ─────────────────────────────────────────────────────────

export function runClassification(data, featureCols, targetCol, iterations) {
  const classes = [...new Set(data.map(r => String(r[targetCol])))]
  const normStats = buildNormStats(data, featureCols)

  const trainData = data.map(r => {
    const input = {}
    featureCols.forEach(col => {
      input[col] = normalize(r[col], normStats[col].min, normStats[col].max)
    })
    const output = {}
    classes.forEach(c => { output[c] = 0 })
    output[String(r[targetCol])] = 1
    return { input, output }
  })

  const net = new brain.NeuralNetwork({ hiddenLayers: [8, 4], activation: 'sigmoid' })
  const result = net.train(trainData, {
    iterations,
    errorThresh: 0.005,
    log: false,
  })

  const predictions = data.map(r => {
    const input = {}
    featureCols.forEach(col => {
      input[col] = normalize(r[col], normStats[col].min, normStats[col].max)
    })
    const raw = net.run(input)
    const predicted = Object.entries(raw).sort((a, b) => b[1] - a[1])[0][0]
    const actual = String(r[targetCol])
    return { actual, predicted, correct: actual === predicted }
  })

  const accuracy = predictions.filter(p => p.correct).length / predictions.length
  return {
    task: 'classification',
    metrics: {
      error: result.error,
      iterations: result.iterations,
      accuracy: Math.round(accuracy * 10000) / 100,
    },
    predictions,
    classes,
    net,
    normStats,
    featureCols,
    targetCol,
  }
}

// ── Regression ─────────────────────────────────────────────────────────────

export function runRegression(data, featureCols, targetCol, iterations) {
  const allCols = [...featureCols, targetCol]
  const normStats = buildNormStats(data, allCols)

  const trainData = data.map(r => {
    const input = {}
    featureCols.forEach(col => {
      input[col] = normalize(r[col], normStats[col].min, normStats[col].max)
    })
    return {
      input,
      output: [normalize(r[targetCol], normStats[targetCol].min, normStats[targetCol].max)],
    }
  })

  const net = new brain.NeuralNetwork({ hiddenLayers: [8, 4], activation: 'sigmoid' })
  const result = net.train(trainData, {
    iterations,
    errorThresh: 0.005,
    log: false,
  })

  const { min, max } = normStats[targetCol]
  const predictions = data.map(r => {
    const input = {}
    featureCols.forEach(col => {
      input[col] = normalize(r[col], normStats[col].min, normStats[col].max)
    })
    const predNorm = net.run(input)[0]
    const actual = Number(r[targetCol])
    const predicted = Math.round(denormalize(predNorm, min, max) * 100) / 100
    return { actual, predicted, error: Math.abs(actual - predicted) }
  })

  const rmse = Math.sqrt(
    predictions.reduce((s, p) => s + (p.actual - p.predicted) ** 2, 0) / predictions.length
  )
  const mae = predictions.reduce((s, p) => s + p.error, 0) / predictions.length

  return {
    task: 'regression',
    metrics: {
      error: result.error,
      iterations: result.iterations,
      rmse: Math.round(rmse * 100) / 100,
      mae: Math.round(mae * 100) / 100,
    },
    predictions,
    targetCol,
    net,
    normStats,
    featureCols,
  }
}

// ── Inference ──────────────────────────────────────────────────────────────

export function predictRegression(net, normStats, featureCols, targetCol, data) {
  const { min, max } = normStats[targetCol]
  const outCol = `predicted_${targetCol}`
  return data.map(r => {
    const input = {}
    featureCols.forEach(col => {
      const s = normStats[col]
      input[col] = s ? normalize(r[col] ?? 0, s.min, s.max) : 0
    })
    const predNorm = net.run(input)[0]
    return { ...r, [outCol]: Math.round(denormalize(predNorm, min, max) * 100) / 100 }
  })
}

export function predictClassification(net, normStats, featureCols, targetCol, data) {
  const outCol = `predicted_${targetCol}`
  return data.map(r => {
    const input = {}
    featureCols.forEach(col => {
      const s = normStats[col]
      input[col] = s ? normalize(r[col] ?? 0, s.min, s.max) : 0
    })
    const raw = net.run(input)
    const predicted = Object.entries(raw).sort((a, b) => b[1] - a[1])[0][0]
    return { ...r, [outCol]: predicted }
  })
}

// ── Time Series ────────────────────────────────────────────────────────────

export function runTimeSeries(data, col, forecastSteps, iterations) {
  const series = data.map(r => Number(r[col])).filter(v => !isNaN(v))
  const { min, max } = calcStats(series)
  const normalized = series.map(v => normalize(v, min, max))

  const net = new brain.recurrent.LSTMTimeStep({ hiddenLayers: [8] })
  const result = net.train([normalized], {
    iterations,
    errorThresh: 0.01,
    log: false,
  })

  const rawForecast = net.forecast(normalized, forecastSteps)
  const forecast = rawForecast.map((v, i) => ({
    step: `+${i + 1}`,
    value: Math.round(denormalize(v, min, max) * 100) / 100,
  }))

  const historySample = series.slice(-10).map((v, i) => ({
    step: `t-${9 - i}`,
    value: v,
    type: 'actual',
  }))

  return {
    task: 'timeseries',
    metrics: {
      error: result.error,
      iterations: result.iterations,
    },
    forecast,
    chartData: [
      ...historySample,
      ...forecast.map(f => ({ step: f.step, value: f.value, type: 'forecast' })),
    ],
    col,
  }
}
