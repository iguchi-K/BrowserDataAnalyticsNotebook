import { store } from '../store.js'
import { utils } from '../utils/analysis.js'
import { setCellOutput } from './cell-registry.js'
import * as brain from 'brain.js'

/**
 * Execute a JS cell. Injects:
 *   - datasets: { [name]: data[] }
 *   - utils: analysis utilities
 *   - brain: brain.js library
 *   - console: captured console (logs collected)
 */
export async function executeJSCell(cellId, code) {
  const logs = []
  const capturedConsole = {
    log: (...args) => logs.push({ level: 'log', args: args.map(safeStringify) }),
    warn: (...args) => logs.push({ level: 'warn', args: args.map(safeStringify) }),
    error: (...args) => logs.push({ level: 'error', args: args.map(safeStringify) }),
    info: (...args) => logs.push({ level: 'info', args: args.map(safeStringify) }),
  }

  // Build named dataset map (name -> data[])
  const datasets = buildDatasetMap()

  try {
    // Wrap in async function to support top-level await
    const fn = new Function(
      'datasets', 'utils', 'brain', 'console',
      `"use strict";\nreturn (async () => {\n${code}\n})()`
    )
    const result = await fn(datasets, utils, brain, capturedConsole)
    setCellOutput(cellId, { type: 'value', value: result, logs })
  } catch (err) {
    setCellOutput(cellId, { type: 'error', logs }, {
      message: err.message,
      stack: err.stack,
    })
  }
}

function buildDatasetMap() {
  const map = {}
  for (const ds of Object.values(store.state.datasets)) {
    map[ds.name] = ds.data
  }
  return map
}

function safeStringify(val) {
  if (val === null) return 'null'
  if (val === undefined) return 'undefined'
  if (typeof val === 'string') return val
  if (typeof val === 'number' || typeof val === 'boolean') return String(val)
  try {
    return JSON.stringify(val, null, 2)
  } catch {
    return String(val)
  }
}
