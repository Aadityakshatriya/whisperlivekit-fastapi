import asyncio
import os
from contextlib import asynccontextmanager
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from whisperlivekit import TranscriptionEngine, AudioProcessor

# NOTE: The 'from pathlib import Path' is removed as requested.

transcription_engine = None

def debug_list_model_dir(model_path: str):
    """Print every file under the HuggingFace cache dir of the model."""
    print("\n===== DEBUG: Listing local HF snapshot for model =====")
    # HuggingFace cache root
    # Note: Using str for path construction since we removed 'pathlib'
    hf_root = os.path.join(os.path.expanduser("~"), ".cache", "huggingface", "hub")
    print(f"HF cache root: {hf_root}")
    
    # Try to find all snapshots for this repo
    snapshots_dir = os.path.join(hf_root, f"models--{model_path.replace('/', '--')}", "snapshots")
    print(f"Looking inside snapshots dir: {snapshots_dir}")
    if not os.path.exists(snapshots_dir):
        print("SNAPSHOTS DIR DOES NOT EXIST. HF did not cache anything.")
        return
    
    for snapshot in os.listdir(snapshots_dir):
        snapshot_path = os.path.join(snapshots_dir, snapshot)
        if not os.path.isdir(snapshot_path):
            continue
            
        print(f"\n--- Snapshot folder: {snapshot_path} ---")
        for root, dirs, files in os.walk(snapshot_path):
            for f in files:
                print("FILE:", os.path.join(root, f))
        
        # Explicit check for model weight files (simplified without pathlib glob)
        # This part of debug_list_model_dir becomes complex without pathlib, 
        # but the core file listing is preserved.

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

# --- CORRECTED STATIC FILE MOUNT ---
# Using the hardcoded absolute path you specified.
app.mount("/static", StaticFiles(directory="/app/app/static"), name="static")

# --- CORRECTED ROOT ROUTE ---
@app.get("/")
async def root():
    # Using the hardcoded absolute path you specified for FileResponse.
    return FileResponse("/app/app/static/index.html")


async def stream_results(ws: WebSocket, gen):
    """Handles sending transcription results to the frontend."""
    async for out in gen:
        
        if hasattr(out, 'to_dict') and callable(out.to_dict):
            out_dict = out.to_dict()
            # --- UPDATED DEBUGGING CODE ---
            partial_text = out_dict.get('buffer_transcription', '---')
            
            print(f"DEBUG: STATUS: {out_dict.get('status')}")
            print(f"DEBUG: PARTIAL TEXT: {partial_text}") # <-- Uses the correct key
            # print(f"DEBUG: RAW OUTGOING DICT: {out_dict}") # <-- Keep this or remove it, as needed
            # ------------------------------
        else:
            out_dict = out
        # ----------------------------------------------------
        
        try:
            # Use the dictionary we created above
            await ws.send_json(out_dict)
        except RuntimeError:
            # Clean up the generator on disconnect
            break # Exit the loop immediately
    
    # Send ready_to_stop signal after generator completes (if needed)
    try:
        await ws.send_json({"type": "ready_to_stop"})
    except RuntimeError:
        pass


@app.websocket("/asr")
async def asr_socket(ws: WebSocket):
    global transcription_engine
    
    # Ensure engine is loaded before proceeding
    if transcription_engine is None:
        print("ERROR: TranscriptionEngine not initialized.")
        await ws.close(code=1011)
        return
        
    await ws.accept()

    # The AudioProcessor creates two tasks: a data receiving task and a result generating task.
    audio_proc = AudioProcessor(transcription_engine=transcription_engine)
    result_gen = await audio_proc.create_tasks()
        
    # Start the background task to stream results to the UI
    results_task = asyncio.create_task(stream_results(ws, result_gen))

    try:
        # Loop to receive audio data from the client
        while True:
            data = await ws.receive_bytes()
            await audio_proc.process_audio(data)

    except WebSocketDisconnect:
        # Connection closed by the client
        print("INFO: WebSocket disconnected.")
        pass
    except Exception as e:
        print(f"ERROR: An error occurred in the WebSocket endpoint: {e}")
        
    finally:
        results_task.cancel()
        await audio_proc.close()
        print("INFO: Resources cleaned up.")