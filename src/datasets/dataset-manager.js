import Papa from 'papaparse'
import { store } from '../store.js'

let datasetCounter = 1

function uniqueName(baseName) {
  const names = Object.keys(store.state.datasets)
  if (!names.includes(baseName)) return baseName
  let i = 2
  while (names.includes(`${baseName}_${i}`)) i++
  return `${baseName}_${i}`
}

export function loadCSV(file) {
  return new Promise((resolve, reject) => {
    Papa.parse(file, {
      header: true,
      skipEmptyLines: true,
      dynamicTyping: true,
      complete(results) {
        const baseName = file.name.replace(/\.csv$/i, '') || `dataset_${datasetCounter++}`
        const name = uniqueName(baseName)
        const dataset = {
          name,
          data: results.data,
          columns: results.meta.fields || [],
          rowCount: results.data.length,
          fileName: file.name,
        }
        store.update(s => { s.datasets[name] = dataset })
        resolve(dataset)
      },
      error(err) {
        reject(err)
      },
    })
  })
}

export function renameDataset(oldName, newName) {
  if (oldName === newName) return
  store.update(s => {
    const ds = s.datasets[oldName]
    if (!ds) return
    s.datasets[newName] = { ...ds, name: newName }
    delete s.datasets[oldName]
    // Update all cell configs that reference the old name
    s.cells.forEach(cell => {
      if (cell.content && typeof cell.content === 'object') {
        if (cell.content.datasetId === oldName) cell.content.datasetId = newName
      }
    })
  })
}

export function removeDataset(name) {
  store.update(s => { delete s.datasets[name] })
}

export function getDatasets() {
  return store.state.datasets
}
