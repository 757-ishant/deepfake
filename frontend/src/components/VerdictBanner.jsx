import React from 'react'
import { ShieldCheck, ShieldAlert, Clock, Database, Film, Image as ImageIcon, Volume2 } from 'lucide-react'
import { formatModalityLabel, normalizeVerdict } from '../api/client'

export default function VerdictBanner({ result }) {
  if (!result) return null

  const verdict = normalizeVerdict(result.verdict)
  const isFake = verdict === 'FAKE'

  const verdictSubtitle = isFake
    ? 'Synthetic generation or digital manipulation indicators detected.'
    : 'Visual and acoustic signals align with authentic recording patterns.'

  const mediaType = String(result.modality || result.media_type || '').toLowerCase()
  const modalityLabel = formatModalityLabel(mediaType)
  let ModalityIcon = Film
  if (mediaType === 'image') ModalityIcon = ImageIcon
  else if (mediaType === 'audio') ModalityIcon = Volume2

  const latencyMs =
    typeof result.inference_time_ms === 'number' && Number.isFinite(result.inference_time_ms)
      ? `${Math.round(result.inference_time_ms)} ms`
      : '—'
  const scanId = result.scan_id != null ? `#${result.scan_id}` : 'Pending'

  const bannerBorder = isFake ? 'border-red-700/60' : 'border-emerald-700/50'
  const bannerBg = isFake
    ? 'from-red-950/50 via-slate-950/75 to-black/80'
    : 'from-emerald-950/40 via-slate-950/75 to-black/80'
  const titleColor = isFake ? 'text-red-400' : 'text-emerald-400'
  const badgeCls = isFake
    ? 'bg-red-950/60 text-red-300 border-red-700/50'
    : 'bg-emerald-950/60 text-emerald-300 border-emerald-700/50'
  const Icon = isFake ? ShieldAlert : ShieldCheck

  return (
    <div className="space-y-3">
      <div className={`frosted-card rounded-2xl p-6 sm:p-7 border ${bannerBorder} bg-gradient-to-r ${bannerBg} relative overflow-hidden transition-all duration-500`}>
        <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-5 relative z-10">
          <div className="flex items-start sm:items-center space-x-4">
            <div className={`p-4 rounded-2xl bg-black/60 border border-white/10 ${titleColor} flex-shrink-0`}>
              <Icon className="w-10 h-10" />
            </div>

            <div className="space-y-1">
              <div className="flex items-center space-x-2">
                <span className="text-[11px] font-mono tracking-widest uppercase text-slate-400">
                  FINAL VERDICT
                </span>
                <span className="text-[10px] font-mono px-2 py-0.5 rounded bg-black/60 border border-white/10 text-slate-300">
                  Record {scanId}
                </span>
              </div>

              <h2 className={`text-3xl sm:text-4xl font-extrabold font-mono tracking-tight ${titleColor}`}>
                {verdict}
              </h2>

              <p className="text-xs sm:text-sm text-slate-300 max-w-2xl leading-relaxed">
                {verdictSubtitle}
              </p>
            </div>
          </div>

          <div className="flex items-center self-start lg:self-center">
            <div className={`px-4 py-2.5 rounded-xl border text-xs sm:text-sm font-mono font-semibold tracking-wide ${badgeCls}`}>
              {isFake ? 'SYNTHETIC CONTENT' : 'AUTHENTIC MEDIA'}
            </div>
          </div>
        </div>
      </div>

      <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
        <div className="frosted-card rounded-xl p-3.5 border border-white/10 flex items-center space-x-3">
          <ModalityIcon className="w-4 h-4 text-slate-400 flex-shrink-0" />
          <div>
            <span className="text-[10px] font-mono text-slate-400 block uppercase">Media Type</span>
            <span className="text-xs font-mono font-medium text-slate-100">{modalityLabel}</span>
          </div>
        </div>

        <div className="frosted-card rounded-xl p-3.5 border border-white/10 flex items-center space-x-3">
          <Clock className="w-4 h-4 text-slate-400 flex-shrink-0" />
          <div>
            <span className="text-[10px] font-mono text-slate-400 block uppercase">Processing Time</span>
            <span className="text-xs font-mono font-medium text-slate-100">{latencyMs}</span>
          </div>
        </div>

        <div className="frosted-card rounded-xl p-3.5 border border-white/10 flex items-center space-x-3">
          <Database className="w-4 h-4 text-slate-400 flex-shrink-0" />
          <div>
            <span className="text-[10px] font-mono text-slate-400 block uppercase">Audit Reference</span>
            <span className="text-xs font-mono font-medium text-slate-100">{scanId}</span>
          </div>
        </div>
      </div>
    </div>
  )
}
