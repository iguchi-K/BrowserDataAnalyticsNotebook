import Papa from 'papaparse'
import { store } from '../store.js'

let datasetCounter = 1

function generateName() {
  return `dataset_${datasetCounter++}`
}

export function loadCSV(file) {
  return new Promise((resolve, reject) => {
    Papa.parse(file, {
      header: true,
      skipEmptyLines: true,
      dynamicTyping: true,
      complete(results) {
        const id = crypto.randomUUID()
        const name = file.name.replace(/\.csv$/i, '') || generateName()
        const dataset = {
          id,
          name,
          data: results.data,
          columns: results.meta.fields || [],
          rowCount: results.data.length,
          fileName: file.name,
        }
        store.update(s => { s.datasets[id] = dataset })
        resolve(dataset)
      },
      error(err) {
        reject(err)
      },
    })
  })
}

export function renameDataset(id, newName) {
  store.update(s => {
    if (s.datasets[id]) s.datasets[id].name = newName
  })
}

export function removeDataset(id) {
  store.update(s => { delete s.datasets[id] })
}

export function getDatasets() {
  return store.state.datasets
}
