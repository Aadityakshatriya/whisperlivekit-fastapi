import asyncio
from contextlib import asynccontextmanager
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from whisperlivekit import TranscriptionEngine, AudioProcessor

transcription_engine = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global transcription_engine

    # Loading custom HF model
    transcription_engine = TranscriptionEngine(
        model = "small",
        model_path="aadityakshatriya/whisper-small-fine-tuned-ct2",
        backend="faster-whisper",   # faster whisper backend 
        device="cpu",        # HF Spaces CPU
        language="hi",
        target_language = "hi"
    )

    print("Model loaded. Ready.")
    yield

app = FastAPI(lifespan=lifespan)

app.mount("/static", StaticFiles(directory="/app/app/static"), name="static")

@app.get("/")
async def root():
    return FileResponse("/app/app/static/index.html")


async def stream_results(ws: WebSocket, gen):
    async for out in gen:
        await ws.send_json(out)
    await ws.send_json({"type": "ready_to_stop"})

@app.websocket("/asr")
async def asr_socket(ws: WebSocket):
    await ws.accept()
    audio_proc = AudioProcessor(transcription_engine=transcription_engine)
    result_gen = await audio_proc.create_tasks()
    asyncio.create_task(stream_results(ws, result_gen))

    try:
        while True:
            data = await ws.receive_bytes()
            await audio_proc.process_audio(data)
    except WebSocketDisconnect:
        pass
