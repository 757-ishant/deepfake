import React, { useState, useRef, useEffect } from 'react'
import { Upload, FileImage, FileAudio, FileVideo, X, Loader2, ArrowRight, AlertCircle } from 'lucide-react'
import { ALL_ALLOWED_EXTS, validateMediaFile } from '../api/client'

export default function DropZone({ onAnalyze, isAnalyzing, disabled }) {
  const [file, setFile] = useState(null)
  const [previewUrl, setPreviewUrl] = useState(null)
  const [mediaType, setMediaType] = useState(null)
  const [validationError, setValidationError] = useState(null)
  const [isDragOver, setIsDragOver] = useState(false)
  const inputRef = useRef(null)

  useEffect(() => {
    return () => {
      if (previewUrl) {
        URL.revokeObjectURL(previewUrl)
      }
    }
  }, [previewUrl])

  const handleFileSelect = (selectedFile) => {
    if (!selectedFile) return

    const validation = validateMediaFile(selectedFile)
    if (!validation.valid) {
      setValidationError(validation.error)
      return
    }

    setValidationError(null)
    setFile(selectedFile)
    setMediaType(validation.category)

    if (previewUrl) {
      URL.revokeObjectURL(previewUrl)
    }
    const url = URL.createObjectURL(selectedFile)
    setPreviewUrl(url)
  }

  const handleDrop = (e) => {
    e.preventDefault()
    setIsDragOver(false)
    if (disabled || isAnalyzing) return
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      handleFileSelect(e.dataTransfer.files[0])
    }
  }

  const handleClear = () => {
    if (previewUrl) {
      URL.revokeObjectURL(previewUrl)
    }
    setFile(null)
    setPreviewUrl(null)
    setMediaType(null)
    setValidationError(null)
    if (inputRef.current) inputRef.current.value = ''
  }

  const handleRunScan = () => {
    if (!file || isAnalyzing) return
    onAnalyze(file)
  }

  return (
    <div className="frosted-card rounded-2xl p-6 sm:p-7 border border-white/10 relative overflow-hidden">
      {/* Header */}
      <div className="flex items-center justify-between mb-5 flex-wrap gap-3">
        <div className="flex items-center space-x-3">
          <div className="p-2.5 rounded-xl bg-black/60 border border-white/10 text-slate-300">
            <Upload className="w-5 h-5" />
          </div>
          <div>
            <h3 className="text-base font-bold font-mono text-slate-100 tracking-wide">
              Media Ingestion & Scanner
            </h3>
            <p className="text-xs sm:text-sm text-slate-350">
              Drag & drop an image, audio clip, or video file to verify authenticity
            </p>
          </div>
        </div>

        {file && (
          <button
            type="button"
            onClick={handleClear}
            disabled={isAnalyzing}
            className="flex items-center space-x-1.5 text-xs font-mono px-3.5 py-1.5 rounded-xl bg-black/60 hover:bg-black/80 text-slate-300 hover:text-white border border-white/10 transition-colors disabled:opacity-50"
          >
            <X className="w-3.5 h-3.5" />
            <span>Remove Media</span>
          </button>
        )}
      </div>

      {validationError && (
        <div className="mb-4 rounded-xl p-3.5 bg-red-950/50 border border-red-700/50 flex items-start space-x-2.5 text-xs text-red-200">
          <AlertCircle className="w-4 h-4 text-red-400 flex-shrink-0 mt-0.5" />
          <span>{validationError}</span>
        </div>
      )}

      {!file ? (
        <div
          onDragOver={(e) => {
            e.preventDefault()
            setIsDragOver(true)
          }}
          onDragLeave={() => setIsDragOver(false)}
          onDrop={handleDrop}
          onClick={() => inputRef.current?.click()}
          className={`border-2 border-dashed rounded-xl p-8 sm:p-10 text-center transition-all cursor-pointer flex flex-col items-center justify-center min-h-[210px] ${
            isDragOver
              ? 'border-slate-300 bg-slate-900/60'
              : 'border-white/15 hover:border-white/30 bg-black/30 hover:bg-black/45'
          }`}
        >
          <input
            ref={inputRef}
            type="file"
            className="hidden"
            accept={ALL_ALLOWED_EXTS.join(',')}
            onChange={(e) => {
              if (e.target.files && e.target.files[0]) {
                handleFileSelect(e.target.files[0])
              }
            }}
          />

          <div className="w-14 h-14 rounded-2xl bg-black/60 border border-white/10 flex items-center justify-center text-slate-300 mb-3 shadow-lg">
            <Upload className="w-6 h-6" />
          </div>

          <p className="text-sm sm:text-base font-semibold text-slate-150 mb-1">
            Drag and drop media here, or <span className="text-slate-100 underline underline-offset-4">browse your computer</span>
          </p>
          <p className="text-xs text-slate-400 max-w-lg mb-5">
            Supported formats: Images (JPG, PNG, WEBP, BMP), Audio (WAV, MP3, M4A, FLAC, OGG), and Video (MP4, MOV, AVI, MKV, WEBM)
          </p>

          <div className="flex flex-wrap items-center justify-center gap-2.5 text-[11px] font-mono text-slate-300">
            <span className="px-3 py-1 rounded-lg bg-black/60 border border-white/10 flex items-center space-x-1.5">
              <FileImage className="w-3.5 h-3.5 text-slate-300" />
              <span>Image</span>
            </span>
            <span className="px-3 py-1 rounded-lg bg-black/60 border border-white/10 flex items-center space-x-1.5">
              <FileAudio className="w-3.5 h-3.5 text-amber-400" />
              <span>Audio</span>
            </span>
            <span className="px-3 py-1 rounded-lg bg-black/60 border border-white/10 flex items-center space-x-1.5">
              <FileVideo className="w-3.5 h-3.5 text-emerald-400" />
              <span>Video</span>
            </span>
          </div>
        </div>
      ) : (
        <div className="bg-black/50 rounded-xl p-5 border border-white/10 flex flex-col md:flex-row gap-6 items-center">
          <div className="w-full md:w-64 h-48 bg-black/80 rounded-xl overflow-hidden border border-white/10 flex items-center justify-center relative flex-shrink-0">
            {mediaType === 'Image' && (
              <img
                src={previewUrl}
                alt="Upload preview"
                className="w-full h-full object-contain"
              />
            )}
            {mediaType === 'Audio' && (
              <div className="flex flex-col items-center justify-center p-3 text-center space-y-2 w-full">
                <div className="p-3 rounded-full bg-amber-900/30 text-amber-300 border border-amber-600/40">
                  <FileAudio className="w-8 h-8" />
                </div>
                <audio src={previewUrl} controls className="w-full h-8 mt-2" />
              </div>
            )}
            {mediaType === 'Video' && (
              <video
                src={previewUrl}
                controls
                className="w-full h-full object-contain"
              />
            )}
          </div>

          <div className="flex-1 w-full space-y-3 min-w-0">
            <div className="flex items-center space-x-2.5 flex-wrap gap-1">
              <span className="text-xs font-mono font-bold px-2.5 py-0.5 rounded uppercase bg-slate-800 text-slate-200 border border-white/15">
                {mediaType}
              </span>
              <span className="text-xs font-mono text-slate-400">
                {(file.size / (1024 * 1024)).toFixed(2)} MB
              </span>
            </div>

            <h4 className="text-base font-mono font-semibold text-slate-100 break-words" title={file.name}>
              {file.name}
            </h4>

            <p className="text-xs sm:text-sm text-slate-350 leading-relaxed">
              Media ready for multimodal inspection across visual structure, frame continuity, and acoustic speech characteristics.
            </p>

            <div className="pt-2">
              <button
                type="button"
                onClick={handleRunScan}
                disabled={isAnalyzing}
                className="w-full sm:w-auto min-h-[46px] py-3 px-8 rounded-xl bg-slate-200 hover:bg-white text-slate-950 font-bold font-mono text-xs sm:text-sm tracking-wider uppercase transition-all shadow-md disabled:opacity-50 flex items-center justify-center space-x-2.5"
              >
                {isAnalyzing ? (
                  <>
                    <Loader2 className="w-4 h-4 animate-spin text-slate-950" />
                    <span>Analyzing Media...</span>
                  </>
                ) : (
                  <>
                    <span>Verify Media</span>
                    <ArrowRight className="w-4 h-4" />
                  </>
                )}
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  )
}
