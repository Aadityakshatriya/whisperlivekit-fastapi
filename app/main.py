import asyncio
import os
from pathlib import Path
from contextlib import asynccontextmanager
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from whisperlivekit import TranscriptionEngine, AudioProcessor

transcription_engine = None

def debug_list_model_dir(model_path: str):
    """Print every file under the HuggingFace cache dir of the model."""
    print("\n===== DEBUG: Listing local HF snapshot for model =====")
    # HuggingFace cache root
    hf_root = Path.home() / ".cache" / "huggingface" / "hub"
    print(f"HF cache root: {hf_root}")
    # Try to find all snapshots for this repo
    snapshots_dir = hf_root / f"models--{model_path.replace('/', '--')}" / "snapshots"
    print(f"Looking inside snapshots dir: {snapshots_dir}")
    if not snapshots_dir.exists():
        print("SNAPSHOTS DIR DOES NOT EXIST. HF did not cache anything.")
        return
    for snapshot in snapshots_dir.iterdir():
        print(f"\n--- Snapshot folder: {snapshot} ---")
        for root, dirs, files in os.walk(snapshot):
            for f in files:
                print("FILE:", Path(root) / f)
        # Explicit check for model weight files
        pt_files = list(snapshot.glob("**/*.pt"))
        bin_files = list(snapshot.glob("**/*.bin"))
        safe_files = list(snapshot.glob("**/*.safetensors"))
        print("\nWeight file detection:")
        print("*.pt files:", pt_files)
        print("*.bin files:", bin_files)
        print("*.safetensors files:", safe_files)
    print("===== END DEBUG =====\n")

@asynccontextmanager
async def lifespan(app: FastAPI):
    global transcription_engine
    model_repo = "aadityakshatriya/whisper-small-fine-tuned"
    print("\n========== APP STARTUP DEBUG ==========")
    print(f"Attempting to load model from HF repo: {model_repo}")
    debug_list_model_dir(model_repo)
    try:
        # Configuration for custom CTranslate2 model loading via faster-whisper backend
        transcription_engine = TranscriptionEngine(model=model_repo, backend="faster-whisper", lan="hi")
        print("SUCCESS: TranscriptionEngine initialized.")
    except Exception as e:
        print("\n***** ERROR DURING TranscriptionEngine INIT *****")
        print("Exception:", e)
        print("Reprinting HF model directory for comparison:")
        debug_list_model_dir(model_repo)
        raise
    print("Model loaded. Ready.")
    print("=======================================\n")
    yield

app = FastAPI(lifespan=lifespan)
app.mount("/static", StaticFiles(directory="/app/app/static"), name="static")

@app.get("/")
async def root():
    return FileResponse("/app/app/static/index.html")

async def stream_results(ws: WebSocket, gen):
    """Handles sending transcription results to the frontend."""
    async for out in gen:
        
        # ----------------------------------------------------
        # --- NEW DEBUGGING CODE: Print the actual dictionary ---
        # ----------------------------------------------------
        if hasattr(out, 'to_dict') and callable(out.to_dict):
            out_dict = out.to_dict()
            print(f"DEBUG: OUTGOING KEYS: {list(out_dict.keys())}")
            print(f"DEBUG: OUTGOING TEXT: {out_dict.get('text', out_dict.get('partial', 'NOT_FOUND'))}")
        else:
            out_dict = out
        # ----------------------------------------------------
        
        try:
            # Use the dictionary we created above
            await ws.send_json(out_dict)
                
        except RuntimeError:
            print("INFO: Stream results task stopped due to client disconnect.")
            return

    try:
        await ws.send_json({"type": "ready_to_stop"})
    except RuntimeError:
        pass

@app.websocket("/asr")
async def asr_socket(ws: WebSocket):
    await ws.accept()
    # 
    # The AudioProcessor creates two tasks: a data receiving task and a result generating task.
    audio_proc = AudioProcessor(transcription_engine=transcription_engine)
    result_gen = await audio_proc.create_tasks()
    
    # Start the background task to stream results to the UI
    asyncio.create_task(stream_results(ws, result_gen))
    
    try:
        # Loop to receive audio data from the client
        while True:
            data = await ws.receive_bytes()
            await audio_proc.process_audio(data)
    except WebSocketDisconnect:
        # Connection closed by the client
        pass