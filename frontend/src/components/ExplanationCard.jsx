import React from 'react'
import { ShieldAlert, ShieldCheck, Eye, Mic, CheckCircle2, XCircle } from 'lucide-react'
import { normalizeVerdict } from '../api/client'

const FORBIDDEN_JARGON_RE = /\b(DINOv2|SRM|ConvNeXt|3D-Flicker|XLS-R|Wav2Vec2|Wav2Vec|HPSS|EfficientNet|CLIP|Logistic\s*Meta-Fusion)\b/gi
const PERCENT_RE = /\b\d+(?:\.\d+)?\s*%/g

function sanitizeLine(text) {
  return String(text || '')
    .replace(FORBIDDEN_JARGON_RE, 'analysis signal')
    .replace(PERCENT_RE, '')
    .replace(/\s{2,}/g, ' ')
    .trim()
}

function buildFallbackReasons(result, isFake, mediaType) {
  const isAudio = mediaType === 'audio' || mediaType === 'audiovisual' || Boolean(result?.audio)
  const isVisual = mediaType === 'image' || mediaType === 'video' || mediaType === 'audiovisual' || Boolean(result?.visual)

  if (isFake) {
    const lines = []
    if (isAudio) {
      lines.push(
        'Speech pacing, prosody, and pitch cadence match patterns commonly seen in synthetic or cloned voice audio.',
        'Vocal transitions and micro-timing show unnatural smoothness compared to organic human speech.',
        'Breathing pauses and vocal intervals appear overly uniform rather than natural microphone capture.'
      )
    }
    if (isVisual) {
      lines.push(
        'Frame-to-frame visual texture, edge transitions, or motion continuity show synthetic generation artifacts.',
        'Fine spatial details across sampled frames deviate from unedited camera capture.'
      )
    }
    if (lines.length === 0) {
      lines.push('Detected structural and temporal patterns consistent with synthetic or manipulated media.')
    }
    return lines
  }

  const lines = []
  if (isVisual) {
    lines.push('Visual structure and progression across sampled frames align with authentic capture.')
  }
  if (isAudio) {
    lines.push('Audio track appears authentic with natural acoustic and vocal characteristics.')
  }
  lines.push('No strong signs of synthetic generation or tampering were detected in the analyzed media.')
  return lines
}

export default function ExplanationCard({ result }) {
  if (!result) return null

  const verdict = normalizeVerdict(result.verdict)
  const isFake = verdict === 'FAKE'
  const mediaType = String(result.modality || result.media_type || '').toLowerCase()
  const isAudioOnly = mediaType === 'audio'

  const apiReasons = Array.isArray(result.reasons)
    ? result.reasons.map(sanitizeLine).filter(Boolean)
    : []

  const rawLines = apiReasons.length > 0 ? apiReasons : buildFallbackReasons(result, isFake, mediaType)

  // Strictly cap total explanation lines at 10 (1 takeaway callout + up to 9 detail lines = max 10 lines)
  const detailLines = rawLines.slice(0, 9)

  const takeawayCallout = isFake
    ? isAudioOnly
      ? 'This audio exhibits vocal cadence, timbre, and timing characteristics consistent with synthetic or cloned speech.'
      : 'This media exhibits structural, visual, or acoustic patterns consistent with synthetic generation or manipulation.'
    : 'This media exhibits natural optical and acoustic characteristics consistent with an authentic recording.'

  const panelBorder = isFake ? 'border-red-700/50' : 'border-emerald-700/45'
  const calloutBg = isFake
    ? 'bg-red-950/45 border-red-700/50 text-red-200'
    : 'bg-emerald-950/40 border-emerald-700/45 text-emerald-200'
  const headerTitleColor = isFake ? 'text-red-400' : 'text-emerald-400'
  const CalloutIcon = isFake ? ShieldAlert : ShieldCheck
  const ItemIcon = isFake ? XCircle : CheckCircle2
  const itemIconCls = isFake ? 'text-red-400' : 'text-emerald-400'

  return (
    <div className={`frosted-card rounded-2xl p-6 sm:p-7 border ${panelBorder} space-y-5 transition-all duration-500`}>
      <div className="flex flex-col sm:flex-row sm:items-center justify-between border-b border-white/10 pb-4 gap-2">
        <div className="flex items-center space-x-3">
          <div className="p-2.5 rounded-xl bg-black/60 border border-white/10 text-slate-200">
            {isAudioOnly ? <Mic className="w-5 h-5" /> : <Eye className="w-5 h-5" />}
          </div>
          <div>
            <h3 className={`text-base sm:text-lg font-bold font-mono tracking-wide ${headerTitleColor}`}>
              Why This Media Was Marked {verdict}
            </h3>
            <p className="text-xs sm:text-sm text-slate-350">
              Plain-language summary of the signals observed during inspection
            </p>
          </div>
        </div>

        <span className="text-xs font-mono px-3 py-1 rounded-full bg-black/60 border border-white/10 text-slate-300 self-start sm:self-auto">
          {detailLines.length + 1} Summary Lines
        </span>
      </div>

      {/* Prominent Takeaway Callout (Line 1) */}
      <div className={`p-4 sm:p-5 rounded-xl border ${calloutBg} flex items-start space-x-3.5`}>
        <CalloutIcon className="w-6 h-6 flex-shrink-0 mt-0.5" />
        <p className="text-sm sm:text-base font-semibold leading-relaxed font-sans">
          {takeawayCallout}
        </p>
      </div>

      {/* Structured Plain-Language Explanation Lines (Up to 9 more lines, total <= 10 lines) */}
      <div className="space-y-3">
        {detailLines.map((line, idx) => (
          <div
            key={idx}
            className="p-3.5 sm:p-4 rounded-xl bg-black/40 border border-white/10 flex items-start space-x-3"
          >
            <ItemIcon className={`w-4 h-4 flex-shrink-0 mt-0.5 ${itemIconCls}`} />
            <p className="text-sm sm:text-base text-slate-200 leading-relaxed font-sans">
              {line}
            </p>
          </div>
        ))}
      </div>
    </div>
  )
}
