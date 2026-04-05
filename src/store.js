/**
 * Simple reactive store with event emitter
 */
class Store {
  constructor(initialState) {
    this._state = initialState
    this._listeners = {}
  }

  get state() {
    return this._state
  }

  on(event, listener) {
    if (!this._listeners[event]) this._listeners[event] = []
    this._listeners[event].push(listener)
    return () => this.off(event, listener)
  }

  off(event, listener) {
    if (!this._listeners[event]) return
    this._listeners[event] = this._listeners[event].filter(l => l !== listener)
  }

  emit(event, payload) {
    if (!this._listeners[event]) return
    this._listeners[event].forEach(l => l(payload))
  }

  update(updater) {
    updater(this._state)
    this.emit('change', this._state)
  }
}

export const store = new Store({
  cells: [],
  datasets: {},
  activeCell: null,
})
