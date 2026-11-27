import React, { useState, useEffect, useCallback } from 'react'
import { Database, RefreshCw, Search, ShieldCheck, ShieldAlert } from 'lucide-react'
import { fetchHistory, fetchStats, formatModalityLabel } from '../api/client'

export default function AuditLogTable({ onRefreshTrigger }) {
  const [history, setHistory] = useState([])
  const [stats, setStats] = useState(null)
  const [loading, setLoading] = useState(false)
  const [notice, setNotice] = useState(null)
  const [filter, setFilter] = useState('')

  const loadAuditData = useCallback(async () => {
    setLoading(true)
    try {
      const [histRes, statsRes] = await Promise.all([fetchHistory(25), fetchStats()])
      if (histRes.ok) {
        setHistory(histRes.scans)
        setNotice(null)
      } else {
        setNotice('Audit history temporarily unavailable while backend is connecting.')
      }
      if (statsRes) {
        setStats(statsRes)
      }
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => {
    loadAuditData()
  }, [loadAuditData, onRefreshTrigger])

  const filteredHistory = history.filter((row) => {
    if (!filter) return true
    const term = filter.toLowerCase()
    return (
      row.file_name.toLowerCase().includes(term) ||
      row.verdict.toLowerCase().includes(term) ||
      row.media_type.toLowerCase().includes(term)
    )
  })

  return (
    <div className="frosted-card rounded-2xl p-6 sm:p-7 border border-white/10 space-y-5">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 border-b border-white/10 pb-4">
        <div className="flex items-center space-x-3">
          <div className="p-2.5 rounded-xl bg-black/60 border border-white/10 text-emerald-400">
            <Database className="w-5 h-5" />
          </div>
          <div>
            <h3 className="text-base font-bold font-mono text-slate-100 tracking-wide">
              Verification Audit History
            </h3>
            <p className="text-xs sm:text-sm text-slate-350">
              Recent scan records stored in database
            </p>
          </div>
        </div>

        <div className="flex items-center space-x-2.5">
          <div className="relative">
            <Search className="w-3.5 h-3.5 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2" />
            <input
              type="text"
              placeholder="Filter audit records..."
              value={filter}
              onChange={(e) => setFilter(e.target.value)}
              className="bg-black/60 text-xs font-mono text-slate-200 pl-9 pr-3.5 py-2 rounded-xl border border-white/15 focus:border-slate-400 focus:outline-none w-44 sm:w-56"
            />
          </div>

          <button
            type="button"
            onClick={loadAuditData}
            disabled={loading}
            className="p-2 rounded-xl bg-black/60 hover:bg-black/80 text-slate-300 hover:text-white border border-white/15 transition-colors disabled:opacity-50"
            title="Refresh Audit Records"
          >
            <RefreshCw className={`w-4 h-4 ${loading ? 'animate-spin' : ''}`} />
          </button>
        </div>
      </div>

      {stats && (
        <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
          <div className="bg-black/40 p-3 rounded-xl border border-white/10">
            <span className="text-[10px] font-mono text-slate-400 uppercase block">Total Scans</span>
            <span className="text-lg font-bold font-mono text-slate-100">{stats.total_scans}</span>
          </div>
          <div className="bg-black/40 p-3 rounded-xl border border-white/10">
            <span className="text-[10px] font-mono text-red-400 uppercase block">Marked FAKE</span>
            <span className="text-lg font-bold font-mono text-red-400">{stats.deepfake_count}</span>
          </div>
          <div className="bg-black/40 p-3 rounded-xl border border-white/10">
            <span className="text-[10px] font-mono text-emerald-400 uppercase block">Marked REAL</span>
            <span className="text-lg font-bold font-mono text-emerald-400">{stats.real_count}</span>
          </div>
          <div className="bg-black/40 p-3 rounded-xl border border-white/10">
            <span className="text-[10px] font-mono text-slate-350 uppercase block">Avg Latency</span>
            <span className="text-lg font-bold font-mono text-slate-200">{stats.avg_latency_ms} ms</span>
          </div>
        </div>
      )}

      {notice && (
        <div className="text-xs font-mono text-amber-300 bg-amber-950/35 border border-amber-600/35 rounded-xl px-3.5 py-2.5">
          {notice}
        </div>
      )}

      <div className="overflow-x-auto rounded-xl border border-white/10">
        <table className="w-full text-left text-xs font-mono">
          <thead className="bg-black/70 text-slate-400 uppercase text-[10px] tracking-wider border-b border-white/10">
            <tr>
              <th className="py-3 px-3.5">Scan ID</th>
              <th className="py-3 px-3.5">Timestamp</th>
              <th className="py-3 px-3.5">File Name</th>
              <th className="py-3 px-3.5">Modality</th>
              <th className="py-3 px-3.5">Verdict</th>
              <th className="py-3 px-3.5">Status</th>
              <th className="py-3 px-3.5 text-right">Latency</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-white/5 text-slate-300">
            {filteredHistory.length > 0 ? (
              filteredHistory.map((row, idx) => {
                const isFake = row.verdict === 'FAKE'
                const badgeCls = isFake
                  ? 'bg-red-950/60 text-red-300 border-red-700/50'
                  : 'bg-emerald-950/60 text-emerald-300 border-emerald-700/50'
                const statusLabel = isFake ? 'Synthetic Markers' : 'Authentic Media'
                const Icon = isFake ? ShieldAlert : ShieldCheck

                return (
                  <tr key={row.scan_id ?? idx} className="hover:bg-white/5 transition-colors">
                    <td className="py-3 px-3.5 text-slate-400 font-bold">
                      {row.scan_id != null ? `#${row.scan_id}` : '—'}
                    </td>
                    <td className="py-3 px-3.5 text-slate-400 whitespace-nowrap">{row.created_at}</td>
                    <td className="py-3 px-3.5 text-white font-medium max-w-[220px] truncate" title={row.file_name}>
                      {row.file_name}
                    </td>
                    <td className="py-3 px-3.5 uppercase text-[10px] text-slate-300">
                      {formatModalityLabel(row.media_type)}
                    </td>
                    <td className="py-3 px-3.5">
                      <span className={`inline-flex items-center space-x-1 px-2.5 py-0.5 rounded-full text-[10px] font-bold border ${badgeCls}`}>
                        <Icon className="w-3 h-3" />
                        <span>{row.verdict}</span>
                      </span>
                    </td>
                    <td className="py-3 px-3.5 text-slate-350">{statusLabel}</td>
                    <td className="py-3 px-3.5 text-right text-slate-400 whitespace-nowrap">
                      {row.inference_time_ms != null ? `${Math.round(row.inference_time_ms)} ms` : '—'}
                    </td>
                  </tr>
                )
              })
            ) : (
              <tr>
                <td colSpan="7" className="py-8 text-center text-slate-500 text-xs">
                  {loading ? 'Querying verification audit records...' : 'No scan records available.'}
                </td>
              </tr>
            )}
          </tbody>
        </table>
      </div>
    </div>
  )
}
