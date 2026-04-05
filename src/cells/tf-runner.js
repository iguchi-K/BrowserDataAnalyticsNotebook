import * as tf from '@tensorflow/tfjs'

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

// ── Regression ─────────────────────────────────────────────────────────────

export async function runTFRegression(data, featureCols, targetCol, epochs, lr, onProgress) {
  const allCols = [...featureCols, targetCol]
  const normStats = buildNormStats(data, allCols)

  const xArr = data.map(r => featureCols.map(col => normalize(r[col], normStats[col].min, normStats[col].max)))
  const yArr = data.map(r => [normalize(r[targetCol], normStats[targetCol].min, normStats[targetCol].max)])

  const xs = tf.tensor2d(xArr)
  const ys = tf.tensor2d(yArr)

  const model = tf.sequential()
  model.add(tf.layers.dense({ units: 16, activation: 'relu', inputShape: [featureCols.length] }))
  model.add(tf.layers.dense({ units: 8, activation: 'relu' }))
  model.add(tf.layers.dense({ units: 1 }))
  model.compile({ optimizer: tf.train.adam(lr), loss: 'meanSquaredError' })

  const lossHistory = []
  await model.fit(xs, ys, {
    epochs,
    batchSize: Math.min(32, data.length),
    callbacks: {
      onEpochEnd: (epoch, logs) => {
        lossHistory.push(logs.loss)
        if (onProgress) onProgress({ epoch: epoch + 1, epochs, loss: logs.loss })
      },
    },
  })
  xs.dispose()
  ys.dispose()

  const { min, max } = normStats[targetCol]
  const predictions = data.map(r => {
    const inputArr = featureCols.map(col => normalize(r[col], normStats[col].min, normStats[col].max))
    const inputTensor = tf.tensor2d([inputArr])
    const predNorm = model.predict(inputTensor).dataSync()[0]
    inputTensor.dispose()
    const actual = Number(r[targetCol])
    const predicted = Math.round(denormalize(predNorm, min, max) * 100) / 100
    return { actual, predicted, error: Math.abs(actual - predicted) }
  })

  const rmse = Math.sqrt(predictions.reduce((s, p) => s + (p.actual - p.predicted) ** 2, 0) / predictions.length)
  const mae = predictions.reduce((s, p) => s + p.error, 0) / predictions.length

  return {
    task: 'regression',
    metrics: {
      epochs,
      finalLoss: lossHistory[lossHistory.length - 1]?.toFixed(6),
      rmse: Math.round(rmse * 100) / 100,
      mae: Math.round(mae * 100) / 100,
    },
    predictions,
    targetCol,
    model,
    normStats,
    featureCols,
    lossHistory,
  }
}

// ── Classification ─────────────────────────────────────────────────────────

export async function runTFClassification(data, featureCols, targetCol, epochs, lr, onProgress) {
  const classes = [...new Set(data.map(r => String(r[targetCol])))]
  const normStats = buildNormStats(data, featureCols)

  const xArr = data.map(r => featureCols.map(col => normalize(r[col], normStats[col].min, normStats[col].max)))
  const yArr = data.map(r => {
    const oneHot = new Array(classes.length).fill(0)
    oneHot[classes.indexOf(String(r[targetCol]))] = 1
    return oneHot
  })

  const xs = tf.tensor2d(xArr)
  const ys = tf.tensor2d(yArr)

  const model = tf.sequential()
  model.add(tf.layers.dense({ units: 16, activation: 'relu', inputShape: [featureCols.length] }))
  model.add(tf.layers.dense({ units: 8, activation: 'relu' }))
  model.add(tf.layers.dense({ units: classes.length, activation: 'softmax' }))
  model.compile({
    optimizer: tf.train.adam(lr),
    loss: 'categoricalCrossentropy',
    metrics: ['accuracy'],
  })

  const lossHistory = []
  const accHistory = []
  await model.fit(xs, ys, {
    epochs,
    batchSize: Math.min(32, data.length),
    callbacks: {
      onEpochEnd: (epoch, logs) => {
        lossHistory.push(logs.loss)
        accHistory.push(logs.acc ?? logs.accuracy)
        if (onProgress) onProgress({ epoch: epoch + 1, epochs, loss: logs.loss, acc: logs.acc ?? logs.accuracy })
      },
    },
  })
  xs.dispose()
  ys.dispose()

  const predictions = data.map(r => {
    const inputArr = featureCols.map(col => normalize(r[col], normStats[col].min, normStats[col].max))
    const inputTensor = tf.tensor2d([inputArr])
    const probs = [...model.predict(inputTensor).dataSync()]
    inputTensor.dispose()
    const predictedIdx = probs.indexOf(Math.max(...probs))
    const predicted = classes[predictedIdx]
    const actual = String(r[targetCol])
    return { actual, predicted, correct: actual === predicted }
  })

  const accuracy = predictions.filter(p => p.correct).length / predictions.length

  return {
    task: 'classification',
    metrics: {
      epochs,
      finalLoss: lossHistory[lossHistory.length - 1]?.toFixed(6),
      accuracy: Math.round(accuracy * 10000) / 100,
    },
    predictions,
    classes,
    model,
    normStats,
    featureCols,
    targetCol,
    lossHistory,
    accHistory,
  }
}

// ── Time Series (LSTM) ─────────────────────────────────────────────────────

export async function runTFTimeSeries(data, col, forecastSteps, epochs, lr, windowSize, onProgress) {
  const series = data.map(r => Number(r[col])).filter(v => !isNaN(v))
  if (series.length < windowSize + 1) {
    throw new Error(`データが少なすぎます。${windowSize + 1}行以上必要です。`)
  }

  const { min, max } = calcStats(series)
  const normalized = series.map(v => normalize(v, min, max))

  // Build sliding windows: [windowSize, 1] → [1]
  const windows = []
  const targets = []
  for (let i = 0; i + windowSize < normalized.length; i++) {
    windows.push(normalized.slice(i, i + windowSize).map(v => [v]))
    targets.push([normalized[i + windowSize]])
  }

  const xs = tf.tensor3d(windows) // [samples, windowSize, 1]
  const ys = tf.tensor2d(targets) // [samples, 1]

  const model = tf.sequential()
  model.add(tf.layers.lstm({ units: 16, inputShape: [windowSize, 1] }))
  model.add(tf.layers.dense({ units: 1 }))
  model.compile({ optimizer: tf.train.adam(lr), loss: 'meanSquaredError' })

  const lossHistory = []
  await model.fit(xs, ys, {
    epochs,
    batchSize: Math.min(16, windows.length),
    callbacks: {
      onEpochEnd: (epoch, logs) => {
        lossHistory.push(logs.loss)
        if (onProgress) onProgress({ epoch: epoch + 1, epochs, loss: logs.loss })
      },
    },
  })
  xs.dispose()
  ys.dispose()

  // Iterative multi-step forecast
  let lastWindow = normalized.slice(-windowSize)
  const rawForecast = []
  for (let i = 0; i < forecastSteps; i++) {
    const inputTensor = tf.tensor3d([lastWindow.map(v => [v])])
    const predNorm = model.predict(inputTensor).dataSync()[0]
    inputTensor.dispose()
    rawForecast.push(predNorm)
    lastWindow = [...lastWindow.slice(1), predNorm]
  }

  const forecast = rawForecast.map((v, i) => ({
    step: `+${i + 1}`,
    value: Math.round(denormalize(v, min, max) * 100) / 100,
  }))

  const historySample = series.slice(-10).map((v, i, arr) => ({
    step: `t-${arr.length - 1 - i}`,
    value: v,
  }))

  return {
    task: 'timeseries',
    metrics: {
      epochs,
      finalLoss: lossHistory[lossHistory.length - 1]?.toFixed(6),
    },
    forecast,
    chartData: [
      ...historySample,
      ...forecast.map(f => ({ step: f.step, value: f.value })),
    ],
    col,
    lossHistory,
  }
}

// ── Inference ──────────────────────────────────────────────────────────────

export function predictTFRegression(model, normStats, featureCols, targetCol, data) {
  const { min, max } = normStats[targetCol]
  const outCol = `predicted_${targetCol}`
  return data.map(r => {
    const inputArr = featureCols.map(col => {
      const s = normStats[col]
      return s ? normalize(r[col] ?? 0, s.min, s.max) : 0
    })
    const inputTensor = tf.tensor2d([inputArr])
    const predNorm = model.predict(inputTensor).dataSync()[0]
    inputTensor.dispose()
    return { ...r, [outCol]: Math.round(denormalize(predNorm, min, max) * 100) / 100 }
  })
}

export function predictTFClassification(model, normStats, featureCols, targetCol, classes, data) {
  const outCol = `predicted_${targetCol}`
  return data.map(r => {
    const inputArr = featureCols.map(col => {
      const s = normStats[col]
      return s ? normalize(r[col] ?? 0, s.min, s.max) : 0
    })
    const inputTensor = tf.tensor2d([inputArr])
    const probs = [...model.predict(inputTensor).dataSync()]
    inputTensor.dispose()
    const predictedIdx = probs.indexOf(Math.max(...probs))
    return { ...r, [outCol]: classes[predictedIdx] }
  })
}
