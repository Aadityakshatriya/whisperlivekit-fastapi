import asyncio
from contextlib import asynccontextmanager
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from whisperlivekit import TranscriptionEngine, AudioProcessor

transcription_engine = None

@asynccontextmanager
async def lifespan(app: FastAPI):

    import os

    # DEBUG: print actual container filesystem
    print("STATIC EXISTS:", os.path.exists("/app/app/static"))
    print("FILES IN /app/app:", os.listdir("/app/app"))
    print("removed cache")

    global transcription_engine

    # Load YOUR custom HF model
    transcription_engine = TranscriptionEngine(
        model="aadityakshatriya/whisper-small-merged",
        backend="pytorch",   # forces PyTorch backend (correct for custom weights)
        device="cpu",        # HF Spaces CPU
        lan="hi"             # change if needed
    )

    print("Model loaded. Ready.")
    yield

app = FastAPI(lifespan=lifespan)
# Serve index.html from app/static/
app.mount("/", StaticFiles(directory="/app/app/static", html=True), name="static")

async def stream_results(ws: WebSocket, gen):
    async for out in gen:
        await ws.send_json(out)
    await ws.send_json({"type": "ready_to_stop"})

@app.websocket("/asr")
async def asr_socket(ws: WebSocket):
    await ws.accept()
    audio_proc = AudioProcessor(transcription_engine=transcription_engine)
    result_gen = await audio_proc.create_tasks()
    result_task = asyncio.create_task(stream_results(ws, result_gen))

    try:
        while True:
            data = await ws.receive_bytes()
            await audio_proc.process_audio(data)
    except WebSocketDisconnect:
        pass
