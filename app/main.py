import asyncio
from contextlib import asynccontextmanager

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
from whisperlivekit import AudioProcessor, TranscriptionEngine # Only import what's needed

# Initialize global variables
transcription_engine = None
html_content = "" 

# --- Lifespan Function to Initialize Model ---
@asynccontextmanager
async def lifespan(app: FastAPI):
    global transcription_engine
    
    print("\n========== APP STARTUP DEBUG ==========")
    print("Attempting to load model from HF repo: aadityakshatriya/whisper-small-fine-tuned")
    
    try:
        transcription_engine = TranscriptionEngine(
            model="aadityakshatriya/whisper-small-fine-tuned",
            backend="faster-whisper",
            device="cpu", # Use 'cuda' if running on a GPU machine
            language="hi", # Specify Hindi source language
        )
        print("SUCCESS: TranscriptionEngine initialized.")
        print("Model loaded. Ready.")
    except Exception as e:
        print(f"ERROR: Failed to initialize TranscriptionEngine: {e}")
        
    print("=======================================\n")
    yield

app = FastAPI(lifespan=lifespan)

# Load the HTML content once at startup
try:
    # Assuming index.html is in the same directory
    with open("index.html", "r") as f:
        html_content = f.read()
except FileNotFoundError:
    html_content = "<h1>Error: index.html not found!</h1>"


# --- Helper Function for Sending Results ---
async def stream_results(ws: WebSocket, gen):
    """Handles sending transcription results to the frontend."""
    async for out in gen:
        
        # CRITICAL FIX: Ensure we are sending a JSON-serializable dictionary
        if hasattr(out, 'to_dict') and callable(out.to_dict):
            out_dict = out.to_dict()
            # We keep the debug print as it's useful for monitoring!
            print(f"DEBUG: OUTGOING KEYS: {list(out_dict.keys())}")
        else:
            out_dict = {"error": "Invalid output object received from engine."}
            
        try:
            await ws.send_json(out_dict)
                
        except RuntimeError:
            print("INFO: Stream results task stopped due to client disconnect.")
            return

    try:
        await ws.send_json({"type": "ready_to_stop"})
    except RuntimeError:
        pass


# --- WebSocket Endpoint ---
@app.websocket("/asr")
async def websocket_endpoint(websocket: WebSocket):
    global transcription_engine
    
    if transcription_engine is None:
        print("ERROR: TranscriptionEngine not initialized.")
        await websocket.close(code=1011)
        return

    try:
        await websocket.accept()
        print("INFO:     connection open")
        
        audio_processor = AudioProcessor(transcription_engine=transcription_engine) 
        
        results_generator = await audio_processor.create_tasks()
        results_task = asyncio.create_task(stream_results(websocket, results_generator))
        
        # Main loop for receiving audio bytes
        while True:
            try:
                message = await websocket.receive_bytes()
                await audio_processor.process_audio(message) 
            except WebSocketDisconnect:
                break 

    except WebSocketDisconnect:
        print("INFO:     connection closed")
    except Exception as e:
        print(f"ERROR: An error occurred in the WebSocket endpoint: {e}")
    finally:
        results_task.cancel()
        await audio_processor.close()
        print("INFO: Stream results task cancelled.")


# --- HTML Frontend ---
@app.get("/")
async def get():
    """Serves the HTML frontend page."""
    return HTMLResponse(content=html_content, status_code=200)