import asyncio
import os
import sys
from pathlib import Path
from contextlib import asynccontextmanager
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from fastapi.encoders import jsonable_encoder
from whisperlivekit import TranscriptionEngine, AudioProcessor

# --- GLOBAL STATE ---
transcription_engine = None
# --- END GLOBAL STATE ---

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
INDEX_HTML = STATIC_DIR / "index.html"

@asynccontextmanager
async def lifespan(app: FastAPI):
    global transcription_engine
    model_repo = "aadityakshatriya/whisper-small-fine-tuned"

    # No noisy debug logs
    transcription_engine = TranscriptionEngine(
        model=model_repo,
        backend="faster-whisper",
        lan="hi",
    )
    yield

app = FastAPI(lifespan=lifespan)

# --- STATIC FILE MOUNT ---
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

# --- ROOT ROUTE ---
@app.get("/")
async def root():
    return FileResponse(str(INDEX_HTML), headers={"Cache-Control": "no-store, max-age=0"})

async def stream_results(ws: WebSocket, gen):
    """Handles sending transcription results to the frontend."""
    async for out in gen:
        out_dict = out.to_dict() if hasattr(out, "to_dict") and callable(out.to_dict) else out
        try:
            payload = jsonable_encoder(out_dict)

            # Normalize to the schema expected by static/index.html
            if "lines" not in payload and "buffer_transcription" not in payload:
                if "segments" in payload and isinstance(payload["segments"], list):
                    payload = {
                        "lines": [
                            {
                                "text": seg.get("text", ""),
                                "final": seg.get("final") or seg.get("is_final"),
                            }
                            for seg in payload["segments"]
                        ]
                    }
                elif "text" in payload:
                    payload = {
                        "lines": [
                            {
                                "text": payload["text"],
                                "final": payload.get("final") or payload.get("is_final"),
                            }
                        ]
                    }

            if "lines" in payload:
                payload["lines"] = [
                    {
                        **ln,
                        "final": ln.get("final") or ln.get("is_final") or bool(ln.get("text", "").strip()),
                    }
                    for ln in payload["lines"]
                    if ln.get("text", "").strip()
                ]
                if not payload["lines"]:
                    continue

            await ws.send_json(payload)
        except Exception:
            break

    try:
        await ws.send_json({"type": "ready_to_stop"})
    except RuntimeError:
        pass

@app.websocket("/asr")
async def asr_socket(ws: WebSocket):
    global transcription_engine

    if transcription_engine is None:
        await ws.close(code=1011, reason="Model not loaded on server startup.")
        return

    await ws.accept()

    audio_proc = AudioProcessor(transcription_engine=transcription_engine)
    result_gen = await audio_proc.create_tasks()
    results_task = asyncio.create_task(stream_results(ws, result_gen))

    try:
        while True:
            data = await ws.receive_bytes()
            await audio_proc.process_audio(data)
    except WebSocketDisconnect:
        pass
    finally:
        results_task.cancel()
        if hasattr(audio_proc, "close"):
            maybe_close = audio_proc.close
            if asyncio.iscoroutinefunction(maybe_close):
                await maybe_close()
            elif callable(maybe_close):
                maybe_close()