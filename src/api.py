import os
import shutil
import tempfile
from pathlib import Path
from dotenv import load_dotenv

# Ensure .env is loaded from project root if not already in environment
load_dotenv(Path(__file__).resolve().parent.parent / ".env")
load_dotenv()

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from database import get_dashboard_stats, get_recent_scans, init_database, log_scan_result
from inference import AUDIO_EXTS, IMAGE_EXTS, VIDEO_EXTS, analyze_media

ALLOWED_EXTS = IMAGE_EXTS | AUDIO_EXTS | VIDEO_EXTS

app = FastAPI(
    title="Omni-Fake-SET Multimodal Verification API",
    description="Explainable Multimodal Deepfake Detection (Image, Audio, Video) with MySQL Audit Logging",
    version="1.0.0",
)

# Enable CORS so frontend (http://localhost:5173, etc.) can call the API cleanly
origins = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://10.12.132.35:5173",
    "http://localhost:3000",
    "http://127.0.0.1:3000",
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def on_startup():
    init_database()


@app.get("/api/health")
def health_check():
    return {"status": "online", "service": "Omni-Fake-SET API"}


@app.get("/api/stats")
def fetch_stats():
    try:
        return get_dashboard_stats()
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Database error: {e}")


@app.get("/api/history")
def fetch_history(limit: int = 50):
    try:
        return {"scans": get_recent_scans(limit=limit)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Database error: {e}")


@app.post("/api/analyze")
async def analyze_uploaded_file(file: UploadFile = File(...)):
    ext = Path(file.filename or "").suffix.lower()
    if ext not in ALLOWED_EXTS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file format '{ext}'. Allowed: {sorted(ALLOWED_EXTS)}",
        )

    with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
        tmp_path = tmp.name
        shutil.copyfileobj(file.file, tmp)

    try:
        result = analyze_media(tmp_path)
        result["file_name"] = file.filename

        # Log scan into MySQL
        db_record = {
            "file_name": file.filename,
            "media_type": result["media_type"],
            "verdict": result["verdict"],
            "fused_fake_prob": result["fused_fake_prob"],
            "confidence_pct": result["confidence_pct"],
            "visual_fake_prob": result["visual"]["fake_prob"] if result.get("visual") else None,
            "audio_fake_prob": result["audio"]["fake_prob"] if result.get("audio") else None,
            "uncertainty_reason": result.get("uncertainty_reason"),
            "visual_summary": result["visual"]["summary"] if result.get("visual") else None,
            "audio_summary": result["audio"]["summary"] if result.get("audio") else None,
            "inference_time_ms": result["inference_time_ms"],
        }
        scan_id = log_scan_result(db_record)
        result["scan_id"] = scan_id
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("api:app", host="127.0.0.1", port=8000, reload=True)