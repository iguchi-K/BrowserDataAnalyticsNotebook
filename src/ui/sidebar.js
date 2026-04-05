import { store } from '../store.js'
import { loadCSV, renameDataset, removeDataset } from '../datasets/dataset-manager.js'

export function createSidebar() {
  const sidebar = document.createElement('aside')
  sidebar.className = 'sidebar'

  const header = document.createElement('div')
  header.className = 'sidebar-header'
  header.innerHTML = '<span class="sidebar-title">Datasets</span>'

  const uploadBtn = document.createElement('button')
  uploadBtn.className = 'btn-upload'
  uploadBtn.title = 'Load CSV'
  uploadBtn.textContent = '+ CSV'
  uploadBtn.addEventListener('click', () => fileInput.click())

  const fileInput = document.createElement('input')
  fileInput.type = 'file'
  fileInput.accept = '.csv'
  fileInput.multiple = true
  fileInput.style.display = 'none'
  fileInput.addEventListener('change', async () => {
    for (const file of fileInput.files) {
      await loadCSV(file)
    }
    fileInput.value = ''
  })

  header.appendChild(uploadBtn)
  header.appendChild(fileInput)

  const list = document.createElement('div')
  list.className = 'dataset-list'

  function render() {
    list.innerHTML = ''
    const datasets = Object.values(store.state.datasets)
    if (!datasets.length) {
      list.innerHTML = '<div class="dataset-empty">No datasets loaded</div>'
      return
    }
    datasets.forEach(ds => {
      const item = document.createElement('div')
      item.className = 'dataset-item'

      const nameEl = document.createElement('span')
      nameEl.className = 'dataset-name'
      nameEl.textContent = ds.name
      nameEl.title = 'Double-click to rename'
      nameEl.addEventListener('dblclick', () => {
        const input = document.createElement('input')
        input.className = 'dataset-rename-input'
        input.value = ds.name
        nameEl.replaceWith(input)
        input.focus()
        input.select()
        function commit() {
          const newName = input.value.trim() || ds.name
          renameDataset(ds.name, newName)
        }
        input.addEventListener('blur', commit)
        input.addEventListener('keydown', e => {
          if (e.key === 'Enter') { commit(); input.blur() }
          if (e.key === 'Escape') { input.replaceWith(nameEl) }
        })
      })

      const meta = document.createElement('span')
      meta.className = 'dataset-meta'
      meta.textContent = `${ds.rowCount}r × ${ds.columns.length}c`

      const deleteBtn = document.createElement('button')
      deleteBtn.className = 'dataset-delete-btn'
      deleteBtn.title = 'Remove dataset'
      deleteBtn.textContent = '×'
      deleteBtn.addEventListener('click', () => removeDataset(ds.name))

      item.appendChild(nameEl)
      item.appendChild(meta)
      item.appendChild(deleteBtn)
      list.appendChild(item)

      // Preview on hover
      const preview = document.createElement('div')
      preview.className = 'dataset-preview hidden'
      preview.innerHTML = buildPreviewTable(ds)
      item.appendChild(preview)

      nameEl.addEventListener('mouseenter', () => preview.classList.remove('hidden'))
      nameEl.addEventListener('mouseleave', () => preview.classList.add('hidden'))
    })
  }

  store.on('change', render)
  render()

  sidebar.appendChild(header)
  sidebar.appendChild(list)
  return sidebar
}

function buildPreviewTable(ds) {
  const rows = ds.data.slice(0, 5)
  if (!rows.length) return '<em>empty</em>'
  const cols = ds.columns.slice(0, 6)
  const ths = cols.map(c => `<th>${c}</th>`).join('')
  const trs = rows.map(r =>
    `<tr>${cols.map(c => `<td>${r[c] ?? ''}</td>`).join('')}</tr>`
  ).join('')
  return `<table class="preview-table"><thead><tr>${ths}</tr></thead><tbody>${trs}</tbody></table>`
}
