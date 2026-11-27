import React, { Suspense, lazy, useState } from 'react'
import Navbar from './components/Navbar'
import ErrorBoundary from './components/ErrorBoundary'
import DropZone from './components/DropZone'
import VerdictBanner from './components/VerdictBanner'
import ExplanationCard from './components/ExplanationCard'
import GradCamViewer from './components/GradCamViewer'
import AcousticSaliencyChart from './components/AcousticSaliencyChart'
import AuditLogTable from './components/AuditLogTable'
import { analyzeMedia, normalizeVerdict } from './api/client'
import { Shield, Database, AlertCircle, Activity, Eye, Mic } from 'lucide-react'

const FullPageBackground3D = lazy(() => import('./components/FullPageBackground3D'))

const DEMO_PRESETS = [
  { label: 'Idle', verdict: null, analyzing: false, bg: 'hover:border-slate-500/50' },
  { label: 'Analyzing', verdict: null, analyzing: true, bg: 'hover:border-amber-600/60' },
  { label: 'REAL', verdict: 'REAL', analyzing: false, bg: 'hover:border-emerald-700/60' },
  { label: 'FAKE', verdict: 'FAKE', analyzing: false, bg: 'hover:border-red-700/60' },
]

export default function App() {
  const [isAnalyzing, setIsAnalyzing] = useState(false)
  const [result, setResult] = useState(null)
  const [error, setError] = useState(null)
  const [refreshTrigger, setRefreshTrigger] = useState(0)
  const [activeTab, setActiveTab] = useState('analysis')

  const activeVerdict = !isAnalyzing && result?.verdict ? normalizeVerdict(result.verdict) : null
  const isFake = activeVerdict === 'FAKE'
  const isReal = activeVerdict === 'REAL'

  let themeClass = 'theme-idle'
  if (isAnalyzing) themeClass = 'theme-analyzing'
  else if (isFake) themeClass = 'theme-fake'
  else if (isReal) themeClass = 'theme-real'

  const handleAnalyzeFile = async (file) => {
    setIsAnalyzing(true)
    setResult(null)
    setError(null)

    try {
      const data = await analyzeMedia(file)
      setResult(data)
      setRefreshTrigger((prev) => prev + 1)
    } catch (err) {
      setError(err?.message || 'Failed to reach the verification backend.')
    } finally {
      setIsAnalyzing(false)
    }
  }

  const handleSetPreset = (preset) => {
    setError(null)
    setIsAnalyzing(preset.analyzing)
    if (preset.analyzing) {
      setResult(null)
    } else if (preset.verdict) {
      const fake = preset.verdict === 'FAKE'
      setResult({
        file_name: 'sample_preview.mp4',
        verdict: preset.verdict,
        inference_time_ms: 420,
        media_type: 'audiovisual',
        modality: 'audiovisual',
        scan_id: 108,
        reasons: fake
          ? [
              'Speech pacing, prosody, and pitch cadence match patterns commonly seen in synthetic or cloned voice audio.',
              'Vocal transitions and micro-timing show unnatural smoothness compared to organic human speech.',
              'Frame-to-frame visual texture, edge transitions, or motion continuity show synthetic generation artifacts.',
              'Cross-modal visual and audio patterns show inconsistencies typical of manipulated or synthetic media.',
            ]
          : [
              'Visual structure and progression across sampled frames align with authentic capture.',
              'Audio track appears authentic with natural acoustic and vocal characteristics.',
              'No strong signs of synthetic generation or tampering were detected in the analyzed media.',
            ],
        visual: null,
        audio: null,
      })
    } else {
      setResult(null)
    }
  }

  return (
    <div className={`min-h-screen flex flex-col relative text-slate-100 ${themeClass}`}>
      <ErrorBoundary fallback={null}>
        <Suspense fallback={null}>
          <FullPageBackground3D isAnalyzing={isAnalyzing} verdict={activeVerdict} />
        </Suspense>
      </ErrorBoundary>

      <div className="relative z-10 flex flex-col min-h-screen">
        <Navbar isFake={isFake} isAnalyzing={isAnalyzing} />

        <main className="flex-1 max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-7 w-full space-y-7">
          <div className="flex flex-col sm:flex-row sm:items-center justify-between border-b border-white/10 pb-4 gap-3">
            <div className="flex items-center space-x-2">
              <button
                type="button"
                onClick={() => setActiveTab('analysis')}
                className={`px-4 py-2.5 rounded-xl text-xs font-mono font-bold transition-all flex items-center space-x-2 ${
                  activeTab === 'analysis'
                    ? isAnalyzing
                      ? 'bg-amber-900/40 text-amber-200 border border-amber-500/60'
                      : isFake
                      ? 'bg-red-950/60 text-red-200 border border-red-600/60'
                      : 'bg-black/60 text-slate-100 border border-white/25'
                    : 'text-slate-400 hover:text-white hover:bg-black/40 border border-transparent'
                }`}
              >
                <Shield className="w-4 h-4" />
                <span>Media Verification</span>
              </button>
              <button
                type="button"
                onClick={() => setActiveTab('audit')}
                className={`px-4 py-2.5 rounded-xl text-xs font-mono font-bold transition-all flex items-center space-x-2 ${
                  activeTab === 'audit'
                    ? 'bg-black/60 text-slate-100 border border-white/25'
                    : 'text-slate-400 hover:text-white hover:bg-black/40 border border-transparent'
                }`}
              >
                <Database className="w-4 h-4" />
                <span>Audit Records</span>
              </button>
            </div>

            <div className="flex items-center space-x-1.5 text-[11px] font-mono flex-wrap gap-1">
              <span className="text-slate-400 mr-1 hidden sm:inline">Preview State:</span>
              {DEMO_PRESETS.map((p) => (
                <button
                  type="button"
                  key={p.label}
                  onClick={() => handleSetPreset(p)}
                  className={`px-3 py-1.5 rounded-xl bg-black/60 border border-white/10 text-slate-300 transition-colors ${p.bg}`}
                >
                  {p.label}
                </button>
              ))}
            </div>
          </div>

          {activeTab === 'analysis' && (
            <div className="space-y-7">
              <div className="w-full">
                <DropZone
                  onAnalyze={handleAnalyzeFile}
                  isAnalyzing={isAnalyzing}
                  disabled={false}
                />
              </div>

              {error && (
                <div className="frosted-card rounded-2xl p-4 border border-red-700/50 bg-red-950/40 flex items-start space-x-3 text-red-200 text-xs">
                  <AlertCircle className="w-4 h-4 text-red-400 flex-shrink-0 mt-0.5" />
                  <div>
                    <span className="font-mono font-bold block">Verification Notice:</span>
                    <p className="mt-0.5 text-slate-200">{error}</p>
                  </div>
                </div>
              )}

              {isAnalyzing && (
                <div className="frosted-card rounded-2xl p-8 border border-amber-500/55 bg-amber-950/25 text-center space-y-5">
                  <div className="inline-flex items-center space-x-2.5 px-4 py-1.5 rounded-full bg-amber-900/40 border border-amber-500/45 text-amber-200 font-mono text-xs font-bold tracking-wider">
                    <span className="w-2.5 h-2.5 rounded-full bg-amber-400 animate-ping" />
                    <span>ANALYZING MEDIA STREAM</span>
                  </div>

                  <div className="space-y-1">
                    <h2 className="text-2xl sm:text-4xl font-extrabold font-mono tracking-tight text-amber-200">
                      ANALYZING...
                    </h2>
                    <p className="text-xs sm:text-sm text-amber-200/80 max-w-xl mx-auto leading-relaxed font-sans">
                      Evaluating acoustic cadence, optical texture consistency, and temporal continuity across sampled segments.
                    </p>
                  </div>

                  <div className="flex flex-wrap items-center justify-center gap-3 pt-2 text-xs font-mono text-amber-200">
                    <div className="px-3.5 py-2 rounded-xl bg-black/60 border border-amber-600/40 flex items-center space-x-2">
                      <Mic className="w-4 h-4 text-amber-400 animate-pulse" />
                      <span>Vocal Cadence & Harmonics</span>
                    </div>
                    <div className="px-3.5 py-2 rounded-xl bg-black/60 border border-amber-600/40 flex items-center space-x-2">
                      <Eye className="w-4 h-4 text-amber-400 animate-pulse" />
                      <span>Optical Texture & Boundaries</span>
                    </div>
                    <div className="px-3.5 py-2 rounded-xl bg-black/60 border border-amber-600/40 flex items-center space-x-2">
                      <Activity className="w-4 h-4 text-amber-400 animate-pulse" />
                      <span>Frame Motion Continuity</span>
                    </div>
                  </div>
                </div>
              )}

              {!isAnalyzing && result && (
                <div className="space-y-7">
                  <VerdictBanner result={result} />
                  <ExplanationCard result={result} />

                  {Array.isArray(result.visual?.overlays_base64) && result.visual.overlays_base64.length > 0 && (
                    <GradCamViewer
                      overlays={result.visual.overlays_base64}
                      timestamps={result.visual.timestamps}
                    />
                  )}

                  {Array.isArray(result.audio?.timestamps) && result.audio.timestamps.length > 0 && (
                    <AcousticSaliencyChart
                      timestamps={result.audio.timestamps}
                      scores={result.audio.scores || result.audio.saliency_scores}
                      peakWindow={result.audio.peak_window}
                    />
                  )}
                </div>
              )}

              <div className="pt-2">
                <AuditLogTable onRefreshTrigger={refreshTrigger} />
              </div>
            </div>
          )}

          {activeTab === 'audit' && (
            <div className="space-y-7">
              <AuditLogTable onRefreshTrigger={refreshTrigger} />
            </div>
          )}
        </main>

        <footer className="border-t border-white/10 bg-black/60 backdrop-blur-xl py-5 mt-10">
          <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 flex flex-col sm:flex-row items-center justify-between text-xs font-mono text-slate-400 gap-2">
            <div className="flex items-center space-x-2">
              <span
                className={`w-2 h-2 rounded-full ${
                  isAnalyzing ? 'bg-amber-400' : isFake ? 'bg-red-500' : 'bg-slate-400'
                }`}
              />
              <span className="text-slate-300">Omni-Fake-SET Verification Platform</span>
            </div>
            <div>Multimodal Visual & Acoustic Authenticity Inspection</div>
          </div>
        </footer>
      </div>
    </div>
  )
}
