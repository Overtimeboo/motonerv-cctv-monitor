import traceback
import uuid
from pathlib import Path

from fastapi import FastAPI, File, Form, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from backend.processor import analyze_video


BASE_DIR = Path(__file__).resolve().parent.parent
UPLOAD_DIR = BASE_DIR / "uploads"
OUTPUT_DIR = BASE_DIR / "outputs"
FRONTEND_DIR = BASE_DIR / "frontend"

UPLOAD_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

app = FastAPI(title="CCTV Crowd Monitoring Prototype")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/outputs", StaticFiles(directory=str(OUTPUT_DIR)), name="outputs")


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.post("/api/analyze")
async def analyze(
    file: UploadFile = File(...),
    dwell_threshold: float = Form(5.0),
):
    print("[APP DEBUG] /api/analyze called", flush=True)

    try:
        job_id = str(uuid.uuid4())[:8]
        input_path = UPLOAD_DIR / f"{job_id}_{file.filename}"

        content = await file.read()
        print(f"[APP DEBUG] Upload size: {len(content)} bytes", flush=True)

        with open(input_path, "wb") as f:
            f.write(content)

        print("[APP DEBUG] Upload saved. Starting analyze_video()", flush=True)

        report = analyze_video(
            video_path=str(input_path),
            job_id=job_id,
            dwell_threshold=dwell_threshold,
        )

        print("[APP DEBUG] analyze_video() finished", flush=True)
        return report

    except Exception as e:
        print("[APP ERROR] Analysis failed:", flush=True)
        traceback.print_exc()
        return JSONResponse(status_code=500, content={"error": str(e)})


app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")