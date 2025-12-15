import asyncio
import os
import sys
from contextlib import asynccontextmanager
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from fastapi.encoders import jsonable_encoder
# Assuming whisperlivekit and its components (TranscriptionEngine, AudioProcessor)
# are installed and available in the environment.
from whisperlivekit import TranscriptionEngine, AudioProcessor

# --- GLOBAL STATE ---
transcription_engine = None
# --- END GLOBAL STATE ---

def debug_list_model_dir(model_path: str):
    """Print every file under the HuggingFace cache dir of the model."""
    print("\n===== DEBUG: Listing local HF snapshot for model =====")
    
    # Check if we are in a known environment where cache path might differ (e.g., Docker/HuggingFace Space)
    # The default path is usually $HOME/.cache/huggingface/hub
    hf_cache_home = os.environ.get("HF_HOME", os.path.join(os.path.expanduser("~"), ".cache", "huggingface"))
    hf_root = os.path.join(hf_cache_home, "hub")
    
    print(f"HF cache root: {hf_root}")
    
    # Try to find all snapshots for this repo
    # Note: Replace slashes with double dashes for the directory name
    repo_name_for_path = model_path.replace('/', '--')
    models_dir = os.path.join(hf_root, f"models--{repo_name_for_path}")
    snapshots_dir = os.path.join(models_dir, "snapshots")
    
    print(f"Looking inside snapshots dir: {snapshots_dir}")
    
    if not os.path.exists(snapshots_dir):
        print("SNAPSHOTS DIR DOES NOT EXIST. HF did not cache anything locally yet.")
        return
        
    for snapshot in os.listdir(snapshots_dir):
        snapshot_path = os.path.join(snapshots_dir, snapshot)
        if not os.path.isdir(snapshot_path):
            continue
                    
        print(f"\n--- Snapshot folder: {snapshot_path} ---")
        # List only the top level of the snapshot folder for brevity
        for item in os.listdir(snapshot_path):
            print("ITEM:", item)
            
    print("===== END DEBUG =====\n")

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Startup and Shutdown event handler.
    Loads the TranscriptionEngine asynchronously when the application starts.
    """
    global transcription_engine
    # NOTE: The model path used in the original code
    model_repo = "aadityakshatriya/whisper-small-fine-tuned"

    print("\n========== APP STARTUP DEBUG ==========")
    print(f"Attempting to load model from HF repo: {model_repo}")
    debug_list_model_dir(model_repo)
    
    try:
        # Configuration for custom CTranslate2 model loading via faster-whisper backend
        # Using a fixed language 'hi' (Hindi) as specified in the original code
        transcription_engine = TranscriptionEngine(
            model=model_repo, 
            backend="faster-whisper", 
            lan="hi"
        )
        print("SUCCESS: TranscriptionEngine initialized.")
        
    except Exception as e:
        print("\n***** ERROR DURING TranscriptionEngine INIT *****", file=sys.stderr)
        print(f"Exception: {e}", file=sys.stderr)
        print("Reprinting HF model directory for comparison:", file=sys.stderr)
        debug_list_model_dir(model_repo)
        # Re-raise the exception to prevent the app from starting with a broken engine
        raise
        
    print("Model loaded. Ready.")
    print("=======================================\n")
    yield
    
    # --- Shutdown cleanup (optional, but good practice) ---
    print("INFO: Application shutdown requested. Cleaning up...")
    if transcription_engine:
        # Assuming TranscriptionEngine has a cleanup method if needed
        # transcription_engine.close() 
        pass 
    print("INFO: Cleanup complete.")


app = FastAPI(lifespan=lifespan)

# --- STATIC FILE MOUNT ---
# Assuming the root path is where this file is run from (e.g., /app/app/)
# NOTE: Using the hardcoded absolute path you specified in the original code.
app.mount("/static", StaticFiles(directory="/app/app/static"), name="static")

# --- ROOT ROUTE ---
@app.get("/")
async def root():
    # NOTE: Using the hardcoded absolute path you specified for FileResponse.
    return FileResponse("/app/app/static/index.html")


async def stream_results(ws: WebSocket, gen):
    """Handles sending transcription results to the frontend."""
    async for out in gen:
        out_dict = out.to_dict() if hasattr(out, "to_dict") and callable(out.to_dict) else out
        try:
            print(f"DEBUG: raw out type={type(out_dict)} value={out_dict}", file=sys.stderr)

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
                print(f"DEBUG: normalized payload={payload}", file=sys.stderr)
            else:
                print(f"DEBUG: passthrough payload keys={list(payload.keys())}", file=sys.stderr)

            if "lines" in payload:
                payload["lines"] = [
                    {
                        **ln,
                        "final": ln.get("final") or ln.get("is_final") or bool(ln.get("text", "").strip()),
                    }
                    for ln in payload["lines"]
                    if ln.get("text", "").strip()
                ]
                print(f"DEBUG: normalized lines -> {payload['lines']}", file=sys.stderr)
                if not payload["lines"]:
                    continue

            await ws.send_json(payload)
        except Exception as e:
            print(f"ERROR: Failed to send JSON to client: {e} | payload={out_dict}", file=sys.stderr)
            break

    try:
        await ws.send_json({"type": "ready_to_stop"})
    except RuntimeError:
        pass


@app.websocket("/asr")
async def asr_socket(ws: WebSocket):
    global transcription_engine
    
    # 1. Initialization Check
    if transcription_engine is None:
        print("ERROR: TranscriptionEngine not initialized.", file=sys.stderr)
        await ws.close(code=1011, reason="Model not loaded on server startup.")
        return
            
    await ws.accept()
    
    # 2. Setup Audio Processing
    # The AudioProcessor manages the queue for incoming audio and the result generation
    audio_proc = AudioProcessor(transcription_engine=transcription_engine)
    result_gen = await audio_proc.create_tasks()
            
    # 3. Start Result Streaming Task
    # This task runs in the background to continuously send transcription results to the client
    results_task = asyncio.create_task(stream_results(ws, result_gen))
    
    try:
        # 4. Main Audio Reception Loop
        while True:
            # Continuously receive binary audio data from the client
            data = await ws.receive_bytes()
            # Pass the data to the audio processor's queue
            await audio_proc.process_audio(data)

    except WebSocketDisconnect:
        # 5. Connection closed by the client
        print("INFO: WebSocket disconnected.")
        pass
        
    except Exception as e:
        # 6. General WebSocket Error
        print(f"ERROR: An error occurred in the WebSocket endpoint: {e}", file=sys.stderr)
        
    finally:
        # 7. Cleanup
        results_task.cancel()
        # Clean up the AudioProcessor resources (queues, tasks) if available
        if hasattr(audio_proc, "close"):
            maybe_close = audio_proc.close
            if asyncio.iscoroutinefunction(maybe_close):
                await maybe_close()
            elif callable(maybe_close):
                maybe_close()
        print("INFO: Resources cleaned up.")

# End of Code