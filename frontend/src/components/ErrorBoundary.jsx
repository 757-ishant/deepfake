import React from 'react'

export default class ErrorBoundary extends React.Component {
  constructor(props) {
    super(props)
    this.state = { hasError: false }
  }

  static getDerivedStateFromError() {
    return { hasError: true }
  }

  componentDidCatch() {
    // Prevent uncaught render crashes from breaking the app
  }

  render() {
    if (this.state.hasError) {
      if (this.props.fallback !== undefined) {
        return this.props.fallback
      }
      return (
        <div className="min-h-screen bg-[#0b0e14] text-slate-200 flex items-center justify-center p-6">
          <div className="max-w-md w-full rounded-2xl border border-white/10 bg-[#121722] p-6 text-center space-y-3">
            <h2 className="text-lg font-mono font-semibold text-white">Display Recovery</h2>
            <p className="text-sm text-slate-350">
              A rendering issue occurred. Reload the interface to continue media verification.
            </p>
            <button
              type="button"
              onClick={() => window.location.reload()}
              className="px-4 py-2 rounded-xl bg-slate-200 text-slate-950 font-mono text-xs font-semibold hover:bg-white transition-colors"
            >
              Reload Application
            </button>
          </div>
        </div>
      )
    }

    return this.props.children
  }
}
