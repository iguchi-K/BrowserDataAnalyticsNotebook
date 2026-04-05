import { store } from '../store.js'
import { renderTable } from '../cells/output-renderer.js'
import { updateCellContent } from '../cells/cell-registry.js'

export function createTableCellView(cell) {
  const wrapper = document.createElement('div')
  wrapper.className = 'cell cell-table'
  wrapper.dataset.cellId = cell.id

  // Ensure content is object
  if (typeof cell.content !== 'object' || cell.content === null) {
    cell.content = { datasetId: null, searchQuery: '', sortCol: null, sortDir: 'asc' }
  }

  const config = cell.content

  // --- Controls bar ---
  const controls = document.createElement('div')
  controls.className = 'cell-controls'

  const dsSelect = document.createElement('select')
  dsSelect.className = 'control-select'
  const searchInput = document.createElement('input')
  searchInput.type = 'text'
  searchInput.placeholder = 'Search…'
  searchInput.className = 'control-search'
  searchInput.value = config.searchQuery || ''

  function populateDsSelect() {
    const current = dsSelect.value
    dsSelect.innerHTML = '<option value="">-- Select dataset --</option>'
    Object.values(store.state.datasets).forEach(ds => {
      const opt = document.createElement('option')
      opt.value = ds.name
      opt.textContent = ds.name
      dsSelect.appendChild(opt)
    })
    if (config.datasetId) dsSelect.value = config.datasetId
    else if (current) dsSelect.value = current
  }

  populateDsSelect()
  store.on('change', () => {
    // Re-sync if cell.content was replaced externally (e.g. initial setup in main.js)
    if (cell.content !== config) {
      Object.assign(config, cell.content)
      cell.content = config
    }
    populateDsSelect()
  })

  dsSelect.addEventListener('change', () => {
    config.datasetId = dsSelect.value || null
    updateCellContent(cell.id, { ...config })
    refresh()
  })

  searchInput.addEventListener('input', () => {
    config.searchQuery = searchInput.value
    updateCellContent(cell.id, { ...config })
    refresh()
  })

  controls.appendChild(dsSelect)
  controls.appendChild(searchInput)

  const outputContainer = document.createElement('div')
  outputContainer.className = 'cell-output'

  function refresh() {
    outputContainer.innerHTML = ''
    if (!config.datasetId) {
      outputContainer.innerHTML = '<div class="output-empty">Select a dataset to display</div>'
      return
    }
    const ds = store.state.datasets[config.datasetId]
    if (!ds) {
      outputContainer.innerHTML = '<div class="output-empty">Dataset not found</div>'
      return
    }
    const info = document.createElement('div')
    info.className = 'table-info'
    info.textContent = `${ds.rowCount} rows × ${ds.columns.length} cols`
    outputContainer.appendChild(info)

    const tableEl = renderTable(ds.data, {
      searchQuery: config.searchQuery,
      sortCol: config.sortCol,
      sortDir: config.sortDir,
      onSort(col) {
        if (config.sortCol === col) {
          config.sortDir = config.sortDir === 'asc' ? 'desc' : 'asc'
        } else {
          config.sortCol = col
          config.sortDir = 'asc'
        }
        updateCellContent(cell.id, { ...config })
        refresh()
      },
    })
    outputContainer.appendChild(tableEl)
  }

  refresh()

  controls.addEventListener('click', e => e.stopPropagation())
  wrapper.appendChild(controls)
  wrapper.appendChild(outputContainer)

  return { wrapper }
}
