import React, { useState } from 'react'
import { Waves, AlertCircle } from 'lucide-react'

export default function AcousticSaliencyChart({ timestamps = [], scores = [], peakWindow = null }) {
  const [hoverIndex, setHoverIndex] = useState(null)

  if (!Array.isArray(timestamps) || timestamps.length === 0 || !Array.isArray(scores) || scores.length === 0) {
    return null
  }

  const length = Math.min(timestamps.length, scores.length)
  const times = timestamps.slice(0, length).map((v) => Number(v) || 0)
  const values = scores.slice(0, length).map((v) => Number(v) || 0)

  const minVal = 0
  const maxVal = Math.max(...values, 1.0)
  const minTime = times[0]
  const maxTime = times[times.length - 1] || 1.0
  const timeSpan = maxTime - minTime || 1.0

  const width = 800
  const height = 200
  const padding = { top: 20, right: 30, bottom: 40, left: 55 }
  const plotWidth = width - padding.left - padding.right
  const plotHeight = height - padding.top - padding.bottom

  const getX = (t) => padding.left + ((t - minTime) / timeSpan) * plotWidth
  const getY = (val) => padding.top + plotHeight - ((val - minVal) / (maxVal - minVal || 1)) * plotHeight

  const points = times.map((t, idx) => ({
    x: getX(t),
    y: getY(values[idx]),
    t,
    val: values[idx],
  }))

  const linePath = points.reduce((acc, pt, i) => `${acc} ${i === 0 ? 'M' : 'L'} ${pt.x} ${pt.y}`, '')
  const areaPath = `${linePath} L ${points[points.length - 1].x} ${padding.top + plotHeight} L ${points[0].x} ${padding.top + plotHeight} Z`

  let peakRect = null
  let peakTimeLabel = ''
  if (Array.isArray(peakWindow) && peakWindow.length === 2) {
    const pStart = Math.max(0, Number(peakWindow[0]) || 0).toFixed(1)
    const pEnd = Math.max(0, Number(peakWindow[1]) || 0).toFixed(1)
    peakTimeLabel = pStart === pEnd ? `at ${pStart}s` : `between ${pStart}s and ${pEnd}s`

    const x1 = Math.max(getX(Number(peakWindow[0]) || 0), padding.left)
    const x2 = Math.min(getX(Number(peakWindow[1]) || 0), padding.left + plotWidth)
    if (x2 > x1) {
      peakRect = { x: x1, width: x2 - x1 }
    }
  }

  return (
    <div className="frosted-card rounded-2xl p-6 sm:p-7 border border-white/10 space-y-4">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between border-b border-white/10 pb-4 gap-2">
        <div className="flex items-center space-x-3">
          <div className="p-2.5 rounded-xl bg-black/60 border border-white/10 text-amber-400">
            <Waves className="w-5 h-5" />
          </div>
          <div>
            <h3 className="text-base font-bold font-mono text-slate-150 tracking-wide">
              Acoustic Signal Continuity Timeline
            </h3>
            <p className="text-xs sm:text-sm text-slate-350">
              Temporal tracking of acoustic frequency stability and speech cadence
            </p>
          </div>
        </div>

        {peakTimeLabel && (
          <div className="flex items-center space-x-2 text-xs font-mono px-3.5 py-1.5 rounded-full bg-amber-950/40 border border-amber-600/40 text-amber-300">
            <AlertCircle className="w-4 h-4 text-amber-400" />
            <span>Anomaly Window: {peakTimeLabel}</span>
          </div>
        )}
      </div>

      <div className="relative w-full overflow-hidden bg-black/70 rounded-xl border border-white/10 p-2">
        <svg
          viewBox={`0 0 ${width} ${height}`}
          className="w-full h-auto select-none"
          onMouseLeave={() => setHoverIndex(null)}
        >
          <defs>
            <linearGradient id="calmAreaGradient" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor="#94a3b8" stopOpacity="0.28" />
              <stop offset="100%" stopColor="#94a3b8" stopOpacity="0.0" />
            </linearGradient>

            <linearGradient id="calmAnomalyGradient" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor="#b91c1c" stopOpacity="0.3" />
              <stop offset="100%" stopColor="#b91c1c" stopOpacity="0.05" />
            </linearGradient>
          </defs>

          {[0, 0.33, 0.66, 1.0].map((tick) => {
            const y = getY(tick)
            const label = tick === 1.0 ? 'High' : tick === 0.66 ? 'Elevated' : tick === 0.33 ? 'Moderate' : 'Normal'
            return (
              <g key={tick}>
                <line
                  x1={padding.left}
                  y1={y}
                  x2={padding.left + plotWidth}
                  y2={y}
                  stroke="rgba(255, 255, 255, 0.07)"
                  strokeDasharray="4 4"
                />
                <text
                  x={padding.left - 8}
                  y={y + 3}
                  textAnchor="end"
                  fontSize="9"
                  fill="#64748b"
                  fontFamily="monospace"
                >
                  {label}
                </text>
              </g>
            )
          })}

          {peakRect && (
            <g>
              <rect
                x={peakRect.x}
                y={padding.top}
                width={peakRect.width}
                height={plotHeight}
                fill="url(#calmAnomalyGradient)"
                stroke="#b91c1c"
                strokeWidth="1.2"
                strokeDasharray="3 3"
              />
              <text
                x={peakRect.x + 6}
                y={padding.top + 14}
                fontSize="9"
                fill="#fca5a5"
                fontFamily="monospace"
                fontWeight="bold"
              >
                IRREGULARITY WINDOW
              </text>
            </g>
          )}

          <path d={areaPath} fill="url(#calmAreaGradient)" />

          <path
            d={linePath}
            fill="none"
            stroke="#cbd5e1"
            strokeWidth="2.2"
            strokeLinecap="round"
            strokeLinejoin="round"
          />

          {points.map((pt, i) => (
            <circle
              key={i}
              cx={pt.x}
              cy={pt.y}
              r={hoverIndex === i ? 5 : 2.5}
              fill={hoverIndex === i ? '#ffffff' : '#94a3b8'}
              className="cursor-pointer transition-all"
              onMouseEnter={() => setHoverIndex(i)}
            />
          ))}

          {hoverIndex !== null && points[hoverIndex] && (
            <g>
              <line
                x1={points[hoverIndex].x}
                y1={padding.top}
                x2={points[hoverIndex].x}
                y2={padding.top + plotHeight}
                stroke="#e8edf5"
                strokeWidth="1"
                strokeDasharray="2 2"
              />
              <circle
                cx={points[hoverIndex].x}
                cy={points[hoverIndex].y}
                r="5"
                fill="#e8edf5"
                stroke="#0b0e14"
                strokeWidth="2"
              />
              <rect
                x={Math.min(points[hoverIndex].x + 10, width - 110)}
                y={Math.max(points[hoverIndex].y - 30, 10)}
                width="95"
                height="26"
                rx="5"
                fill="#0b0e14"
                stroke="rgba(255, 255, 255, 0.2)"
                strokeWidth="1"
              />
              <text
                x={Math.min(points[hoverIndex].x + 16, width - 104)}
                y={Math.max(points[hoverIndex].y - 14, 26)}
                fontSize="10"
                fill="#e8edf5"
                fontFamily="monospace"
              >
                Time: {points[hoverIndex].t.toFixed(2)}s
              </text>
            </g>
          )}

          {[0, 0.25, 0.5, 0.75, 1.0].map((ratio) => {
            const t = minTime + ratio * timeSpan
            const x = getX(t)
            return (
              <text
                key={ratio}
                x={x}
                y={padding.top + plotHeight + 18}
                textAnchor="middle"
                fontSize="10"
                fill="#64748b"
                fontFamily="monospace"
              >
                {t.toFixed(1)}s
              </text>
            )
          })}
        </svg>
      </div>

      <div className="flex items-center justify-between text-xs font-mono text-slate-400 px-1">
        <span>Timeline Domain: {minTime.toFixed(2)}s to {maxTime.toFixed(2)}s</span>
        <span>Acoustic Continuity Tracking</span>
      </div>
    </div>
  )
}
