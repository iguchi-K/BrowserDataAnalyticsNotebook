import { EditorView, keymap, lineNumbers, highlightActiveLine, highlightActiveLineGutter } from '@codemirror/view'
import { EditorState } from '@codemirror/state'
import { javascript } from '@codemirror/lang-javascript'
import { defaultKeymap, historyKeymap } from '@codemirror/commands'
import { updateCellContent } from '../cells/cell-registry.js'
import { renderOutput } from '../cells/output-renderer.js'
import { executeJSCell } from '../cells/js-executor.js'
import { store } from '../store.js'

export function createJSCellView(cell) {
  const wrapper = document.createElement('div')
  wrapper.className = 'cell cell-js'
  wrapper.dataset.cellId = cell.id

  const editorContainer = document.createElement('div')
  editorContainer.className = 'cm-editor-container'

  const editorView = new EditorView({
    state: EditorState.create({
      doc: cell.content || '',
      extensions: [
        lineNumbers(),
        highlightActiveLine(),
        highlightActiveLineGutter(),
        javascript(),
        keymap.of([
          ...defaultKeymap,
          ...historyKeymap,
          {
            key: 'Shift-Enter',
            run() { runCell(); return true },
          },
        ]),
        EditorView.updateListener.of(update => {
          if (update.docChanged) {
            const content = update.state.doc.toString()
            updateCellContent(cell.id, content)
            cell.content = content
          }
        }),
      ],
    }),
    parent: editorContainer,
  })

  const outputContainer = document.createElement('div')
  outputContainer.className = 'cell-output'
  outputContainer.dataset.cellId = cell.id

  // Re-render output when store changes (e.g. after execution)
  store.on('change', () => {
    const updated = store.state.cells.find(c => c.id === cell.id)
    if (updated && !updated.running) {
      renderOutput(outputContainer, updated.output, updated.error)
    }
  })

  async function runCell() {
    store.update(s => {
      const c = s.cells.find(x => x.id === cell.id)
      if (c) c.running = true
    })
    outputContainer.innerHTML = '<div class="running-indicator">Running…</div>'
    await executeJSCell(cell.id, editorView.state.doc.toString())
  }

  wrapper.appendChild(editorContainer)
  wrapper.appendChild(outputContainer)

  return { wrapper, runCell }
}
