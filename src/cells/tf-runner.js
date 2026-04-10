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

export async function runTFRegression(data, featureCols, targetCol, epochs, lr, algorithm, onProgress) {
  const allCols = [...featureCols, targetCol]
  const normStats = buildNormStats(data, allCols)

  const xArr = data.map(r => featureCols.map(col => normalize(r[col], normStats[col].min, normStats[col].max)))
  const yArr = data.map(r => [normalize(r[targetCol], normStats[targetCol].min, normStats[targetCol].max)])

  // Decision Tree (pure JS, no TF)
  if (algorithm === 'decision_tree') {
    const tree = buildDecisionTree(xArr, yArr.map(y => y[0]), 0, 6)
    const { min, max } = normStats[targetCol]
    const predictions = data.map((r, i) => {
      const actual = Number(r[targetCol])
      const predNorm = predictTree(tree, xArr[i])
      const predicted = Math.round(denormalize(predNorm, min, max) * 100) / 100
      return { actual, predicted, error: Math.abs(actual - predicted) }
    })
    const rmse = Math.sqrt(predictions.reduce((s, p) => s + (p.actual - p.predicted) ** 2, 0) / predictions.length)
    const mae = predictions.reduce((s, p) => s + p.error, 0) / predictions.length
    return {
      task: 'regression', algorithm: '決定木',
      metrics: { rmse: Math.round(rmse * 100) / 100, mae: Math.round(mae * 100) / 100 },
      predictions, targetCol, normStats, featureCols,
      _tree: tree, _treeType: 'regression',
    }
  }

  const xs = tf.tensor2d(xArr)
  const ys = tf.tensor2d(yArr)

  const model = tf.sequential()
  if (algorithm === 'linear') {
    // Linear Regression: single dense layer, no activation
    model.add(tf.layers.dense({ units: 1, inputShape: [featureCols.length] }))
  } else {
    // Dense Neural Network (default)
    model.add(tf.layers.dense({ units: 16, activation: 'relu', inputShape: [featureCols.length] }))
    model.add(tf.layers.dense({ units: 8, activation: 'relu' }))
    model.add(tf.layers.dense({ units: 1 }))
  }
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

export async function runTFClassification(data, featureCols, targetCol, epochs, lr, algorithm, onProgress) {
  const classes = [...new Set(data.map(r => String(r[targetCol])))]
  const normStats = buildNormStats(data, featureCols)
  const xArr = data.map(r => featureCols.map(col => normalize(r[col], normStats[col].min, normStats[col].max)))
  const yLabels = data.map(r => String(r[targetCol]))

  // Decision Tree (pure JS)
  if (algorithm === 'decision_tree') {
    const tree = buildDecisionTree(xArr, yLabels, 0, 6, classes)
    const predictions = data.map((r, i) => {
      const actual = String(r[targetCol])
      const predicted = String(predictTree(tree, xArr[i]))
      return { actual, predicted, correct: actual === predicted }
    })
    const accuracy = predictions.filter(p => p.correct).length / predictions.length
    return {
      task: 'classification', algorithm: '決定木',
      metrics: { accuracy: Math.round(accuracy * 10000) / 100 },
      predictions, classes, normStats, featureCols, targetCol,
      _tree: tree, _treeType: 'classification',
    }
  }

  const yArr = data.map(r => {
    const oneHot = new Array(classes.length).fill(0)
    oneHot[classes.indexOf(String(r[targetCol]))] = 1
    return oneHot
  })

  const xs = tf.tensor2d(xArr)
  const ys = tf.tensor2d(yArr)

  const model = tf.sequential()
  if (algorithm === 'logistic') {
    // Logistic Regression: single dense layer with softmax
    model.add(tf.layers.dense({ units: classes.length, activation: 'softmax', inputShape: [featureCols.length] }))
  } else {
    // Softmax Neural Network (default)
    model.add(tf.layers.dense({ units: 16, activation: 'relu', inputShape: [featureCols.length] }))
    model.add(tf.layers.dense({ units: 8, activation: 'relu' }))
    model.add(tf.layers.dense({ units: classes.length, activation: 'softmax' }))
  }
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
    model,
    normMin: min,
    normMax: max,
    windowSize,
    forecastSteps,
    lossHistory,
  }
}

// ── Decision Tree (CART, pure JS) ─────────────────────────────────────────

function varianceReduction(left, right) {
  const varOf = arr => {
    if (!arr.length) return 0
    const m = arr.reduce((a, b) => a + b, 0) / arr.length
    return arr.reduce((s, v) => s + (v - m) ** 2, 0) / arr.length
  }
  const n = left.length + right.length
  return (left.length / n) * varOf(left) + (right.length / n) * varOf(right)
}

function giniImpurity(left, right, classes) {
  const gini = arr => {
    if (!arr.length) return 0
    const total = arr.length
    return 1 - classes.reduce((s, c) => {
      const p = arr.filter(v => v === c).length / total
      return s + p * p
    }, 0)
  }
  const n = left.length + right.length
  return (left.length / n) * gini(left) + (right.length / n) * gini(right)
}

function buildDecisionTree(X, y, depth, maxDepth, classes) {
  const isClassification = classes != null
  const mean = y.reduce((a, b) => a + (isClassification ? 0 : b), 0) / y.length
  const majorityClass = isClassification
    ? classes.reduce((best, c) => y.filter(v => v === c).length > y.filter(v => v === best).length ? c : best, classes[0])
    : null

  const leaf = isClassification ? { leaf: true, cls: majorityClass } : { leaf: true, value: mean }
  if (depth >= maxDepth || y.length <= 2) return leaf

  let bestScore = Infinity, bestFeat = -1, bestThresh = 0

  for (let fi = 0; fi < X[0].length; fi++) {
    const vals = [...new Set(X.map(r => r[fi]))].sort((a, b) => a - b)
    for (let ti = 0; ti < vals.length - 1; ti++) {
      const thresh = (vals[ti] + vals[ti + 1]) / 2
      const leftY = [], rightY = []
      X.forEach((r, i) => (r[fi] <= thresh ? leftY : rightY).push(y[i]))
      if (!leftY.length || !rightY.length) continue
      const score = isClassification
        ? giniImpurity(leftY, rightY, classes)
        : varianceReduction(leftY, rightY)
      if (score < bestScore) { bestScore = score; bestFeat = fi; bestThresh = thresh }
    }
  }

  if (bestFeat === -1) return leaf

  const leftX = [], leftY = [], rightX = [], rightY = []
  X.forEach((r, i) => {
    if (r[bestFeat] <= bestThresh) { leftX.push(r); leftY.push(y[i]) }
    else { rightX.push(r); rightY.push(y[i]) }
  })

  return {
    feat: bestFeat, thresh: bestThresh,
    left: buildDecisionTree(leftX, leftY, depth + 1, maxDepth, classes),
    right: buildDecisionTree(rightX, rightY, depth + 1, maxDepth, classes),
  }
}

function predictTree(node, x) {
  if (node.leaf) return node.value ?? node.cls
  return x[node.feat] <= node.thresh ? predictTree(node.left, x) : predictTree(node.right, x)
}

// ── Clustering (K-Means) ───────────────────────────────────────────────────
// Pure JS implementation (no TF tensors needed for small tabular data)

export async function runTFClustering(data, featureCols, k, maxIter, onProgress) {
  if (featureCols.length < 2) throw new Error('特徴量は2列以上選択してください')
  if (k < 2) throw new Error('クラスタ数は2以上にしてください')
  if (data.length < k) throw new Error('データ行数がクラスタ数より少なすぎます')

  const normStats = buildNormStats(data, featureCols)
  const xArr = data.map(r =>
    featureCols.map(col => normalize(r[col], normStats[col].min, normStats[col].max))
  )
  const nFeatures = featureCols.length

  // K-Means++ initialization
  const centroidArr = []
  const usedIdx = new Set()
  centroidArr.push(xArr[Math.floor(Math.random() * xArr.length)])
  usedIdx.add(centroidArr[0])
  for (let ci = 1; ci < k; ci++) {
    const dists = xArr.map(pt => {
      const minD = centroidArr.reduce((m, c) => {
        const d = pt.reduce((s, v, fi) => s + (v - c[fi]) ** 2, 0)
        return Math.min(m, d)
      }, Infinity)
      return minD
    })
    const total = dists.reduce((a, b) => a + b, 0)
    let r = Math.random() * total
    let chosen = 0
    for (let i = 0; i < dists.length; i++) { r -= dists[i]; if (r <= 0) { chosen = i; break } }
    centroidArr.push([...xArr[chosen]])
  }

  let assignments = new Array(data.length).fill(0)

  for (let iter = 0; iter < maxIter; iter++) {
    // Assign
    const newAssign = xArr.map(pt => {
      let best = 0, bestDist = Infinity
      centroidArr.forEach((c, ci) => {
        const d = pt.reduce((s, v, fi) => s + (v - c[fi]) ** 2, 0)
        if (d < bestDist) { bestDist = d; best = ci }
      })
      return best
    })

    // Update centroids
    const sums = Array.from({ length: k }, () => new Array(nFeatures).fill(0))
    const counts = new Array(k).fill(0)
    newAssign.forEach((c, i) => {
      counts[c]++
      xArr[i].forEach((v, fi) => { sums[c][fi] += v })
    })
    centroidArr.forEach((c, ci) => {
      if (counts[ci] > 0) c.forEach((_, fi) => { centroidArr[ci][fi] = sums[ci][fi] / counts[ci] })
    })

    const converged = newAssign.every((a, i) => a === assignments[i])
    assignments = newAssign
    if (onProgress) onProgress({ iter: iter + 1, maxIter })
    if (iter % 10 === 0) await new Promise(r => setTimeout(r, 0))
    if (converged) break
  }

  const inertia = xArr.reduce((sum, pt, i) => {
    const c = assignments[i]
    return sum + pt.reduce((s, v, fi) => s + (v - centroidArr[c][fi]) ** 2, 0)
  }, 0)

  return {
    task: 'clustering',
    algorithm: 'K-Means',
    k,
    assignments,
    data,
    featureCols,
    normStats,
    centroidArr,
    metrics: { inertia: Math.round(inertia * 1000) / 1000 },
  }
}

// ── Anomaly Detection (Autoencoder) ────────────────────────────────────────

export async function runTFAnomalyDetection(data, featureCols, epochs, lr, sigmaMult, onProgress) {
  const normStats = buildNormStats(data, featureCols)
  const xArr = data.map(r =>
    featureCols.map(col => normalize(r[col], normStats[col].min, normStats[col].max))
  )

  const xs = tf.tensor2d(xArr)
  const inputDim = featureCols.length
  const encodingDim = Math.max(1, Math.floor(inputDim / 2))

  const model = tf.sequential()
  model.add(tf.layers.dense({ units: Math.max(encodingDim * 2, 4), activation: 'relu', inputShape: [inputDim] }))
  model.add(tf.layers.dense({ units: encodingDim, activation: 'relu' }))
  model.add(tf.layers.dense({ units: Math.max(encodingDim * 2, 4), activation: 'relu' }))
  model.add(tf.layers.dense({ units: inputDim, activation: 'sigmoid' }))
  model.compile({ optimizer: tf.train.adam(lr), loss: 'meanSquaredError' })

  const lossHistory = []
  await model.fit(xs, xs, {
    epochs,
    batchSize: Math.min(32, data.length),
    callbacks: {
      onEpochEnd: (epoch, logs) => {
        lossHistory.push(logs.loss)
        if (onProgress) onProgress({ epoch: epoch + 1, epochs, loss: logs.loss })
      },
    },
  })

  const reconstructed = model.predict(xs)
  const errors = tf.mean(tf.square(xs.sub(reconstructed)), 1)
  const errorArr = Array.from(await errors.data())

  xs.dispose()
  reconstructed.dispose()
  errors.dispose()

  const mean = errorArr.reduce((a, b) => a + b, 0) / errorArr.length
  const std = Math.sqrt(errorArr.reduce((a, b) => a + (b - mean) ** 2, 0) / errorArr.length)
  const threshold = mean + sigmaMult * std

  const results = data.map((r, i) => ({
    ...r,
    recon_error: Math.round(errorArr[i] * 1e6) / 1e6,
    status: errorArr[i] > threshold ? '異常' : '正常',
  }))

  const anomalyCount = results.filter(r => r.status === '異常').length

  return {
    task: 'anomaly',
    algorithm: 'Autoencoder',
    metrics: {
      epochs,
      finalLoss: lossHistory[lossHistory.length - 1]?.toFixed(6),
      threshold: Math.round(threshold * 1e6) / 1e6,
      anomalyCount,
      normalCount: data.length - anomalyCount,
    },
    results,
    errorArr,
    model,
    normStats,
    featureCols,
    threshold,
    lossHistory,
  }
}

// ── Inference ──────────────────────────────────────────────────────────────

export function predictTFRegression(trainedResult, data) {
  const { model, normStats, featureCols, targetCol, _tree, _treeType } = trainedResult
  const outCol = `predicted_${targetCol}`
  return data.map(r => {
    const inputArr = featureCols.map(col => {
      const s = normStats[col]
      return s ? normalize(r[col] ?? 0, s.min, s.max) : 0
    })
    if (_tree && _treeType === 'regression') {
      const { min, max } = normStats[targetCol]
      const predNorm = predictTree(_tree, inputArr)
      return { ...r, [outCol]: Math.round(denormalize(predNorm, min, max) * 100) / 100 }
    }
    const inputTensor = tf.tensor2d([inputArr])
    const predNorm = model.predict(inputTensor).dataSync()[0]
    inputTensor.dispose()
    const { min, max } = normStats[targetCol]
    return { ...r, [outCol]: Math.round(denormalize(predNorm, min, max) * 100) / 100 }
  })
}

export function predictTFTimeSeries(trainedResult, data) {
  const { model, col, normMin, normMax, windowSize, forecastSteps } = trainedResult
  const series = data.map(r => Number(r[col])).filter(v => !isNaN(v))
  if (series.length < windowSize) {
    throw new Error(`データが少なすぎます。${windowSize}行以上必要です。`)
  }
  const normalized = series.map(v => normalize(v, normMin, normMax))
  let lastWindow = normalized.slice(-windowSize)
  const rawForecast = []
  for (let i = 0; i < forecastSteps; i++) {
    const inputTensor = tf.tensor3d([lastWindow.map(v => [v])])
    const predNorm = model.predict(inputTensor).dataSync()[0]
    inputTensor.dispose()
    rawForecast.push(predNorm)
    lastWindow = [...lastWindow.slice(1), predNorm]
  }
  return rawForecast.map((v, i) => ({
    step: `+${i + 1}`,
    value: Math.round(denormalize(v, normMin, normMax) * 100) / 100,
  }))
}

export function predictTFClustering(trainedResult, data) {
  const { normStats, featureCols, centroidArr } = trainedResult
  return data.map(r => {
    const point = featureCols.map(col => {
      const s = normStats[col]
      return s ? normalize(r[col] ?? 0, s.min, s.max) : 0
    })
    let best = 0, bestDist = Infinity
    centroidArr.forEach((c, ci) => {
      const d = point.reduce((sum, v, fi) => sum + (v - c[fi]) ** 2, 0)
      if (d < bestDist) { bestDist = d; best = ci }
    })
    return { ...r, predicted_cluster: best }
  })
}

export function predictTFAnomalyDetection(trainedResult, data) {
  const { model, normStats, featureCols, threshold } = trainedResult
  const xArr = data.map(r =>
    featureCols.map(col => {
      const s = normStats[col]
      return s ? normalize(r[col] ?? 0, s.min, s.max) : 0
    })
  )
  const xs = tf.tensor2d(xArr)
  const reconstructed = model.predict(xs)
  const errors = tf.mean(tf.square(xs.sub(reconstructed)), 1)
  const errorArr = Array.from(errors.dataSync())
  xs.dispose()
  reconstructed.dispose()
  errors.dispose()
  return data.map((r, i) => ({
    ...r,
    recon_error: Math.round(errorArr[i] * 1e6) / 1e6,
    status: errorArr[i] > threshold ? '異常' : '正常',
  }))
}

export function predictTFClassification(trainedResult, data) {
  const { model, normStats, featureCols, targetCol, classes, _tree, _treeType } = trainedResult
  const outCol = `predicted_${targetCol}`
  return data.map(r => {
    const inputArr = featureCols.map(col => {
      const s = normStats[col]
      return s ? normalize(r[col] ?? 0, s.min, s.max) : 0
    })
    if (_tree && _treeType === 'classification') {
      return { ...r, [outCol]: String(predictTree(_tree, inputArr)) }
    }
    const inputTensor = tf.tensor2d([inputArr])
    const probs = [...model.predict(inputTensor).dataSync()]
    inputTensor.dispose()
    const predictedIdx = probs.indexOf(Math.max(...probs))
    return { ...r, [outCol]: classes[predictedIdx] }
  })
}
