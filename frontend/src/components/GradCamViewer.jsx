import React, { useState } from 'react'
import { Eye, ZoomIn, X, Clock } from 'lucide-react'

export default function GradCamViewer({ overlays = [], timestamps = [] }) {
  const [selectedIdx, setSelectedIdx] = useState(null)

  if (!Array.isArray(overlays) || overlays.length === 0) return null

  const getImgSrc = (b64) => {
    if (typeof b64 !== 'string') return ''
    if (b64.startsWith('data:image')) return b64
    return `data:image/png;base64,${b64}`
  }

  return (
    <div className="frosted-card rounded-2xl p-6 sm:p-7 border border-white/10 space-y-4">
      <div className="flex items-center justify-between border-b border-white/10 pb-3 flex-wrap gap-2">
        <div className="flex items-center space-x-2.5">
          <div className="p-2 rounded-xl bg-black/60 border border-white/10 text-slate-300">
            <Eye className="w-4 h-4" />
          </div>
          <div>
            <h3 className="text-sm font-semibold text-slate-150 font-mono tracking-wide">
              Visual Attention Localization
            </h3>
            <p className="text-xs text-slate-350">
              Highlighted regions inspected across sampled frames
            </p>
          </div>
        </div>

        <span className="text-xs font-mono px-2.5 py-1 rounded bg-black/60 border border-white/10 text-slate-300">
          {overlays.length} {overlays.length === 1 ? 'Frame Analyzed' : 'Frames Analyzed'}
        </span>
      </div>

      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        {overlays.map((b64, idx) => {
          const t = Array.isArray(timestamps) && timestamps[idx] != null ? Number(timestamps[idx]) : 0.0

          return (
            <div
              key={idx}
              onClick={() => setSelectedIdx(idx)}
              className="group relative bg-black/70 rounded-xl overflow-hidden border border-white/10 hover:border-white/25 transition-all cursor-pointer shadow-md"
            >
              <div className="aspect-square w-full overflow-hidden bg-black/60 relative">
                <img
                  src={getImgSrc(b64)}
                  alt={`Visual inspection frame ${idx + 1}`}
                  className="w-full h-full object-cover group-hover:scale-105 transition-transform duration-300"
                />
                <div className="absolute inset-0 bg-black/40 opacity-0 group-hover:opacity-100 transition-opacity flex items-center justify-center">
                  <div className="p-2 rounded-full bg-slate-900 text-white shadow-lg border border-white/20">
                    <ZoomIn className="w-4 h-4" />
                  </div>
                </div>
              </div>

              <div className="p-2.5 bg-black/80 border-t border-white/5 flex items-center justify-between text-[11px] font-mono">
                <div className="flex items-center space-x-1 text-slate-300">
                  <Clock className="w-3 h-3 text-slate-400" />
                  <span>t={t.toFixed(2)}s</span>
                </div>
                <span className="text-slate-400">Frame #{idx + 1}</span>
              </div>
            </div>
          )
        })}
      </div>

      {selectedIdx !== null && (
        <div
          className="fixed inset-0 z-50 bg-black/80 backdrop-blur-md flex items-center justify-center p-4"
          onClick={() => setSelectedIdx(null)}
        >
          <div
            className="frosted-card rounded-2xl max-w-3xl w-full p-4 border border-white/20 relative shadow-2xl"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-center justify-between pb-3 border-b border-white/10 mb-3">
              <div className="flex items-center space-x-2">
                <span className="text-xs font-mono font-medium text-slate-200">
                  VISUAL REGION MAP // FRAME #{selectedIdx + 1}
                </span>
                <span className="text-xs font-mono text-slate-400">
                  (Timestamp: {(Number(timestamps?.[selectedIdx]) || 0).toFixed(2)}s)
                </span>
              </div>
              <button
                type="button"
                onClick={() => setSelectedIdx(null)}
                className="p-1.5 rounded-lg bg-black/60 hover:bg-black/80 text-slate-300 hover:text-white transition-colors border border-white/10"
              >
                <X className="w-4 h-4" />
              </button>
            </div>

            <div className="max-h-[70vh] flex items-center justify-center overflow-hidden rounded-xl bg-black border border-white/10">
              <img
                src={getImgSrc(overlays[selectedIdx])}
                alt="Selected inspection frame"
                className="max-h-[70vh] w-auto object-contain"
              />
            </div>
          </div>
        </div>
      )}
    </div>
  )
}
