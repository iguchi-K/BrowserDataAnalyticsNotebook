/**
 * Built-in utility functions available in JS cells as `utils`
 */

export function preview(data, n = 5) {
  if (!Array.isArray(data)) return data
  return data.slice(0, n)
}

export function selectColumns(data, cols) {
  if (!Array.isArray(data)) return []
  return data.map(row => {
    const result = {}
    cols.forEach(col => { result[col] = row[col] })
    return result
  })
}

export function filterRows(data, fn) {
  if (!Array.isArray(data)) return []
  return data.filter(fn)
}

export function groupBy(data, key) {
  if (!Array.isArray(data)) return {}
  return data.reduce((acc, row) => {
    const k = row[key]
    if (!acc[k]) acc[k] = []
    acc[k].push(row)
    return acc
  }, {})
}

export function summarize(data, rules) {
  if (!Array.isArray(data) || !data.length) return {}
  const result = {}
  for (const [col, ops] of Object.entries(rules)) {
    result[col] = {}
    const values = data.map(r => r[col]).filter(v => v != null && !isNaN(Number(v))).map(Number)
    if (ops.includes('count')) result[col].count = data.length
    if (ops.includes('sum')) result[col].sum = values.reduce((a, b) => a + b, 0)
    if (ops.includes('mean')) result[col].mean = values.length ? values.reduce((a, b) => a + b, 0) / values.length : null
    if (ops.includes('min')) result[col].min = values.length ? Math.min(...values) : null
    if (ops.includes('max')) result[col].max = values.length ? Math.max(...values) : null
    if (ops.includes('median')) {
      if (values.length) {
        const sorted = [...values].sort((a, b) => a - b)
        const mid = Math.floor(sorted.length / 2)
        result[col].median = sorted.length % 2 !== 0 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2
      } else {
        result[col].median = null
      }
    }
  }
  return result
}

/**
 * plot() for use inside JS cells - returns a chart config object
 * that the cell renderer will detect and render
 */
export function plot(data, options = {}) {
  return { __type: 'chart', data, options }
}

export function unique(data, key) {
  if (!Array.isArray(data)) return []
  return [...new Set(data.map(r => r[key]))]
}

export function sortBy(data, key, order = 'asc') {
  if (!Array.isArray(data)) return []
  return [...data].sort((a, b) => {
    const av = a[key], bv = b[key]
    if (av == null) return 1
    if (bv == null) return -1
    const cmp = av < bv ? -1 : av > bv ? 1 : 0
    return order === 'asc' ? cmp : -cmp
  })
}

export function columns(data) {
  if (!Array.isArray(data) || !data.length) return []
  return Object.keys(data[0])
}

export const utils = {
  preview,
  selectColumns,
  filterRows,
  groupBy,
  summarize,
  plot,
  unique,
  sortBy,
  columns,
}
