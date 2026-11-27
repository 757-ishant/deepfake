const RAW_API_BASE = (import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:8000').replace(/\/$/, '')

function resolveUrl(path) {
  const cleanPath = path.startsWith('/') ? path : `/${path}`
  // When served via Vite dev/preview on port 5173, use the Vite /api proxy -> http://127.0.0.1:8000
  if (typeof window !== 'undefined' && window.location.port === '5173') {
    return cleanPath
  }
  return `${RAW_API_BASE}${cleanPath}`
}

export const IMAGE_EXTS = ['.jpg', '.jpeg', '.png', '.webp', '.bmp']
export const AUDIO_EXTS = ['.wav', '.mp3', '.m4a', '.flac', '.ogg', '.aac', '.wma', '.mpeg', '.mpg']
export const VIDEO_EXTS = ['.mp4', '.mov', '.avi', '.mkv', '.webm', '.m4v']
export const ALL_ALLOWED_EXTS = [...IMAGE_EXTS, ...AUDIO_EXTS, ...VIDEO_EXTS]

export function getFileExtension(filename = '') {
  const idx = filename.lastIndexOf('.')
  if (idx === -1) return ''
  return filename.slice(idx).toLowerCase()
}

export function validateMediaFile(file) {
  if (!file || !file.name) {
    return { valid: false, error: 'No file selected. Please choose an image, audio, or video file.' }
  }
  if (file.size <= 0) {
    return { valid: false, error: 'The selected file is empty (0 bytes).' }
  }

  const ext = getFileExtension(file.name)
  if (IMAGE_EXTS.includes(ext)) return { valid: true, category: 'Image' }
  if (AUDIO_EXTS.includes(ext)) return { valid: true, category: 'Audio' }
  if (VIDEO_EXTS.includes(ext)) return { valid: true, category: 'Video' }

  return {
    valid: false,
    error: `Unsupported file format '${ext || 'unknown'}'. Please upload an image, audio, or video file.`,
  }
}

export function normalizeVerdict(rawVerdict) {
  const v = String(rawVerdict || '').trim().toUpperCase()
  if (v === 'FAKE' || v.includes('DEEPFAKE') || v.includes('SYNTHETIC')) {
    return 'FAKE'
  }
  if (v === 'REAL' || v.includes('AUTHENTIC')) {
    return 'REAL'
  }
  if (v.includes('UNCERTAIN')) {
    return 'FAKE'
  }
  return 'REAL'
}

export function formatModalityLabel(rawModality) {
  const m = String(rawModality || '').toLowerCase()
  if (m === 'image') return 'Image'
  if (m === 'audio') return 'Audio'
  if (m === 'video' || m === 'video_silent') return 'Video'
  if (m === 'audiovisual' || m === 'video_audiovisual') return 'Audiovisual Video'
  return 'Media File'
}

async function fetchJsonWithTimeout(path, options = {}, timeoutMs = 10000) {
  const controller = new AbortController()
  const timer = setTimeout(() => controller.abort(), timeoutMs)

  try {
    const response = await fetch(resolveUrl(path), {
      ...options,
      signal: controller.signal,
    })

    const rawText = await response.text()
    let parsed = null
    if (rawText) {
      try {
        parsed = JSON.parse(rawText)
      } catch {
        parsed = null
      }
    }

    if (!response.ok) {
      const detail =
        (parsed && typeof parsed === 'object' && (parsed.detail || parsed.message)) ||
        (response.status >= 502
          ? 'Verification backend is currently unreachable or restarting on port 8000.'
          : `Request failed with status ${response.status}.`)
      const err = new Error(String(detail))
      err.status = response.status
      throw err
    }

    return parsed ?? {}
  } catch (err) {
    if (err?.name === 'AbortError') {
      throw new Error('Request timed out while waiting for the verification server.')
    }
    if (err instanceof TypeError) {
      throw new Error('Cannot reach verification backend at http://127.0.0.1:8000. Ensure FastAPI is running.')
    }
    throw err
  } finally {
    clearTimeout(timer)
  }
}

export async function checkHealth() {
  try {
    const data = await fetchJsonWithTimeout('/api/health', { method: 'GET' }, 4000)
    return {
      online: data?.status === 'online',
      service: data?.service || 'Omni-Fake-SET API',
    }
  } catch {
    return { online: false, service: null }
  }
}

export async function fetchStats() {
  try {
    const data = await fetchJsonWithTimeout('/api/stats', { method: 'GET' }, 8000)
    if (!data || typeof data !== 'object') return null
    return {
      total_scans: Number(data.total_scans) || 0,
      deepfake_count: Number(data.deepfake_count) || 0,
      real_count: Number(data.real_count) || 0,
      avg_latency_ms: Number(data.avg_latency_ms) || 0,
    }
  } catch {
    return null
  }
}

export async function fetchHistory(limit = 25) {
  try {
    const safeLimit = Math.max(1, Math.min(Number(limit) || 25, 100))
    const data = await fetchJsonWithTimeout(`/api/history?limit=${safeLimit}`, { method: 'GET' }, 8000)
    const rawScans = Array.isArray(data?.scans)
      ? data.scans
      : Array.isArray(data?.history)
      ? data.history
      : Array.isArray(data)
      ? data
      : []

    const scans = rawScans.map((row) => ({
      scan_id: row?.scan_id ?? null,
      file_name: String(row?.file_name || 'Unknown file'),
      media_type: String(row?.media_type || 'media'),
      verdict: normalizeVerdict(row?.verdict),
      inference_time_ms:
        typeof row?.inference_time_ms === 'number' && Number.isFinite(row.inference_time_ms)
          ? row.inference_time_ms
          : null,
      created_at: row?.created_at ? String(row.created_at) : '—',
    }))

    return { ok: true, scans }
  } catch (err) {
    return { ok: false, scans: [], error: err?.message || 'Unable to load history.' }
  }
}

export async function analyzeMedia(file) {
  const check = validateMediaFile(file)
  if (!check.valid) {
    throw new Error(check.error)
  }

  const formData = new FormData()
  formData.append('file', file)

  const data = await fetchJsonWithTimeout(
    '/api/analyze',
    {
      method: 'POST',
      body: formData,
    },
    180000
  )

  const verdict = normalizeVerdict(data?.verdict)
  const modality = String(data?.modality || data?.media_type || check.category.toLowerCase())
  const reasons = Array.isArray(data?.reasons)
    ? data.reasons
        .filter((r) => typeof r === 'string' && r.trim().length > 0)
        .map((r) => r.trim())
        .slice(0, 10)
    : []

  return {
    file_name: String(data?.file_name || file.name),
    media_type: modality,
    modality,
    verdict,
    reasons,
    inference_time_ms:
      typeof data?.inference_time_ms === 'number' && Number.isFinite(data.inference_time_ms)
        ? data.inference_time_ms
        : null,
    scan_id: data?.scan_id ?? null,
    visual: data?.visual && typeof data.visual === 'object' ? data.visual : null,
    audio: data?.audio && typeof data.audio === 'object' ? data.audio : null,
  }
}
