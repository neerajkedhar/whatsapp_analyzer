from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from src.chain import analyze_chat
from src.parser import parse_whatsapp_text

app = FastAPI(title="WhatsApp Chat Analyzer API", version="0.1.0")

# Allow frontend apps (React, Flutter web, etc.) to call this API locally
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health_check() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/analyze")
async def analyze_whatsapp_chat(file: UploadFile = File(...)) -> dict:
    if not file.filename or not file.filename.endswith(".txt"):
        raise HTTPException(status_code=400, detail="Please upload a .txt WhatsApp export.")

    raw_bytes = await file.read()
    try:
        raw_text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        raise HTTPException(status_code=400, detail="File must be valid UTF-8 text.")

    parsed = parse_whatsapp_text(raw_text)
    if not parsed.messages:
        raise HTTPException(
            status_code=422,
            detail="No valid WhatsApp messages found. Check the export format.",
        )

    analysis = analyze_chat(parsed)

    return {
        "messages_analyzed": len(parsed.messages),
        "stats": parsed.stats,
        "analysis": analysis.model_dump(),
    }