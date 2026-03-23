"""
Auto Apply Service
FastAPI server that n8n Cloud calls per job row.
Spins up a browser-use AI agent to fill and submit each application.
"""

import os
import json
import asyncio
import logging
from pathlib import Path
from typing import Optional

import yaml
import uvicorn
from fastapi import FastAPI, HTTPException, Header
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from agent import run_application

# ── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)
log = logging.getLogger(__name__)

# ── App ───────────────────────────────────────────────────────────────────────
app = FastAPI(title="Auto Apply Service", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Load profile once at startup ─────────────────────────────────────────────
PROFILE_PATH = Path(__file__).parent / "profile.yaml"
RESUME_PATH  = Path(__file__).parent / "resume.pdf"

if not PROFILE_PATH.exists():
    raise RuntimeError("profile.yaml not found. Fill it in first.")
if not RESUME_PATH.exists():
    raise RuntimeError("resume.pdf not found. Place your resume here.")

profile = yaml.safe_load(PROFILE_PATH.read_text())
log.info(f"Loaded profile for: {profile['first_name']} {profile['last_name']}")

# ── Secret token (set in .env, passed from n8n as Authorization header) ──────
SERVICE_SECRET = os.getenv("SERVICE_SECRET", "changeme-secret-token")

# ── Request / Response models ─────────────────────────────────────────────────
class ApplyRequest(BaseModel):
    job_url: str
    job_title: str
    company: str
    row_id: Optional[str] = ""
    notes: Optional[str] = ""        # e.g. "Workday link" — helps agent

class ApplyResult(BaseModel):
    success: bool
    status: str                      # submitted | needs_human | failed | already_applied
    notes: str
    account_created: bool = False
    account_email: str = ""
    time_taken_seconds: float = 0.0

# ── Routes ────────────────────────────────────────────────────────────────────
@app.get("/health")
def health():
    return {"status": "ok", "applicant": profile["preferred_name"]}


@app.post("/apply", response_model=ApplyResult)
async def apply(
    req: ApplyRequest,
    authorization: Optional[str] = Header(None)
):
    # Auth check
    token = (authorization or "").replace("Bearer ", "")
    if token != SERVICE_SECRET:
        raise HTTPException(status_code=401, detail="Unauthorized")

    log.info(f"Starting application: {req.job_title} @ {req.company} → {req.job_url}")

    import time
    t0 = time.time()

    try:
        result = await run_application(
            url=req.job_url,
            job_title=req.job_title,
            company=req.company,
            profile=profile,
            resume_path=str(RESUME_PATH.resolve()),
            extra_notes=req.notes or "",
        )
    except Exception as e:
        log.error(f"Agent crashed: {e}", exc_info=True)
        result = {
            "success": False,
            "status": "failed",
            "notes": str(e),
            "account_created": False,
            "account_email": "",
        }

    elapsed = round(time.time() - t0, 1)
    result["time_taken_seconds"] = elapsed
    log.info(f"Done in {elapsed}s — status: {result['status']}")
    return ApplyResult(**result)


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=int(os.getenv("PORT", 8000)),
        reload=False,
    )
