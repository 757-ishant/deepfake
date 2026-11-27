import React, { useState, useEffect } from 'react'
import { Shield, ShieldAlert, Loader2 } from 'lucide-react'
import { checkHealth } from '../api/client'

export default function Navbar({ isFake = false, isAnalyzing = false }) {
  const [apiOnline, setApiOnline] = useState(false)

  useEffect(() => {
    let active = true

    const pollHealth = async () => {
      const status = await checkHealth()
      if (active) {
        setApiOnline(Boolean(status.online))
      }
    }

    pollHealth()
    const interval = setInterval(pollHealth, 8000)
    return () => {
      active = false
      clearInterval(interval)
    }
  }, [])

  return (
    <header className="border-b border-white/10 bg-black/55 backdrop-blur-xl sticky top-0 z-30 transition-all duration-500">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 h-16 flex items-center justify-between gap-3">
        <div className="flex items-center space-x-3 min-w-0">
          <div
            className={`w-10 h-10 rounded-xl border flex items-center justify-center flex-shrink-0 transition-all ${
              isAnalyzing
                ? 'bg-amber-900/40 border-amber-500/60 text-amber-300'
                : isFake
                ? 'bg-red-950/60 border-red-600/60 text-red-400'
                : 'bg-black/60 border-white/10 text-slate-300'
            }`}
          >
            {isAnalyzing ? (
              <Loader2 className="w-5 h-5 text-amber-400 animate-spin" />
            ) : isFake ? (
              <ShieldAlert className="w-5 h-5 text-red-400" />
            ) : (
              <Shield className="w-5 h-5 text-slate-300" />
            )}
          </div>

          <div className="min-w-0">
            <div className="flex items-center space-x-2">
              <h1 className="font-mono font-bold text-base sm:text-lg tracking-wider text-slate-100 truncate">
                OMNI-FAKE-SET
              </h1>
              <span
                className={`text-[10px] font-mono px-2.5 py-0.5 rounded-full border whitespace-nowrap ${
                  isAnalyzing
                    ? 'bg-amber-900/40 text-amber-300 border-amber-500/40 font-semibold'
                    : isFake
                    ? 'bg-red-950/60 text-red-300 border-red-500/40 font-semibold'
                    : 'bg-slate-800/70 text-slate-300 border-white/10'
                }`}
              >
                {isAnalyzing ? 'ANALYZING' : isFake ? 'FAKE DETECTED' : 'VERIFICATION'}
              </span>
            </div>
            <p className="text-[11px] text-slate-400 hidden sm:block truncate">
              Multimodal Media Authenticity & Synthetic Content Verification
            </p>
          </div>
        </div>

        <div className="flex items-center space-x-3 text-xs font-mono flex-shrink-0">
          <div
            className={`flex items-center space-x-2 px-3 py-1.5 rounded-full border text-[11px] font-medium transition-all ${
              isAnalyzing
                ? 'bg-amber-950/50 text-amber-300 border-amber-500/40'
                : apiOnline
                ? 'bg-emerald-950/50 text-emerald-300 border-emerald-600/40'
                : 'bg-red-950/50 text-red-300 border-red-600/40'
            }`}
          >
            <span
              className={`w-2 h-2 rounded-full ${
                isAnalyzing
                  ? 'bg-amber-400 animate-pulse'
                  : apiOnline
                  ? 'bg-emerald-500'
                  : 'bg-red-500'
              }`}
            />
            <span>{isAnalyzing ? 'Scanning' : apiOnline ? 'Engine Online' : 'Engine Offline'}</span>
          </div>
        </div>
      </div>
    </header>
  )
}
