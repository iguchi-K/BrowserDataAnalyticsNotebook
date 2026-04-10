import { marked } from 'marked'
import DOMPurify from 'dompurify'
import { EditorView, keymap, lineNumbers, highlightActiveLine } from '@codemirror/view'
import { EditorState } from '@codemirror/state'
import { markdown } from '@codemirror/lang-markdown'
import { defaultKeymap, historyKeymap } from '@codemirror/commands'
import { updateCellContent } from '../cells/cell-registry.js'

export function createTextCellView(cell) {
  const wrapper = document.createElement('div')
  wrapper.className = 'cell cell-text'
  wrapper.dataset.cellId = cell.id

  let isEditing = false
  let editorView = null

  // Preview area
  const preview = document.createElement('div')
  preview.className = 'markdown-preview'
  preview.innerHTML = DOMPurify.sanitize(marked.parse(cell.content || ''))

  // Editor container — hidden by default
  const editorContainer = document.createElement('div')
  editorContainer.className = 'cm-editor-container hidden'

  function startEdit() {
    if (isEditing) return
    isEditing = true
    preview.classList.add('hidden')
    editorContainer.classList.remove('hidden')

    if (!editorView) {
      // Force a synchronous reflow so the container has correct dimensions
      // before CodeMirror initialises — without this, CodeMirror measures
      // 0×0 px (the container just transitioned from display:none) and
      // renders nothing, making the cell appear "closed".
      void editorContainer.offsetHeight

      editorView = new EditorView({
        state: EditorState.create({
          doc: cell.content || '',
          extensions: [
            lineNumbers(),
            highlightActiveLine(),
            markdown(),
            keymap.of([
              ...defaultKeymap,
              ...historyKeymap,
              { key: 'Escape',     run() { stopEdit(); return true } },
              { key: 'Shift-Enter', run() { stopEdit(); return true } },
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
    }
    editorView.focus()
  }

  function stopEdit() {
    if (!isEditing) return
    isEditing = false
    editorContainer.classList.add('hidden')
    preview.classList.remove('hidden')
    preview.innerHTML = DOMPurify.sanitize(marked.parse(cell.content || ''))
  }

  preview.addEventListener('dblclick', startEdit)

  const editBtn = document.createElement('button')
  editBtn.className = 'cell-action-btn'
  editBtn.title = 'Edit'
  editBtn.textContent = '✏️'
  editBtn.addEventListener('click', e => { e.stopPropagation(); isEditing ? stopEdit() : startEdit() })

  wrapper.appendChild(editorContainer)
  wrapper.appendChild(preview)

  return { wrapper, editBtn, stopEdit }
}
