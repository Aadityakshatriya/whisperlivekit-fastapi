import asyncio
from contextlib import asynccontextmanager

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
from whisperlivekit import AudioProcessor, TranscriptionEngine, FrontData # Import FrontData explicitly

# Initialize global variables
transcription_engine = None
html_content = "" # We'll load the HTML later

# --- Lifespan Function to Initialize Model ---
@asynccontextmanager
async def lifespan(app: FastAPI):
    global transcription_engine
    
    # CRITICAL: Load the custom model and set the language for transcription.
    # The 'language' setting here tells the model what to expect.
    # We REMOVE 'target_language' to avoid forcing a translation task.
    print("\n========== APP STARTUP DEBUG ==========")
    print("Attempting to load model from HF repo: aadityakshatriya/whisper-small-fine-tuned")
    
    try:
        transcription_engine = TranscriptionEngine(
            model="aadityakshatriya/whisper-small-fine-tuned",
            backend="faster-whisper",
            device="cpu", # Use 'cuda' if running on a GPU machine
            language="hi", # Specify Hindi source language
            # target_language="hi" # DO NOT SET THIS FOR PURE TRANSCRIPTION
        )
        print("SUCCESS: TranscriptionEngine initialized.")
        print("Model loaded. Ready.")
    except Exception as e:
        print(f"ERROR: Failed to initialize TranscriptionEngine: {e}")
        # You might want to raise the exception or handle it gracefully
        
    print("=======================================\n")
    yield

app = FastAPI(lifespan=lifespan)

# Load the HTML content once at startup
try:
    with open("index.html", "r") as f:
        html_content = f.read()
except FileNotFoundError:
    html_content = "<h1>Error: index.html not found!</h1>"


# --- Helper Function for Sending Results ---
async def stream_results(ws: WebSocket, gen):
    """Handles sending transcription results to the frontend."""
    async for out in gen:
        
        # CRITICAL FIX & DEBUGGING: Ensure we are sending a JSON-serializable dictionary
        if hasattr(out, 'to_dict') and callable(out.to_dict):
            out_dict = out.to_dict()
            # The DEBUG prints that helped us identify the keys!
            print(f"DEBUG: OUTGOING KEYS: {list(out_dict.keys())}")
            
            # Note: We don't try to extract the text here; we let the JS do it.
        else:
            # Fallback if the object isn't a FrontData instance, though it should be.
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
        
        # Create a new AudioProcessor for each connection, passing the shared engine
        audio_processor = AudioProcessor(transcription_engine=transcription_engine) 
        
        # Set up the result stream task
        results_generator = await audio_processor.create_tasks()
        results_task = asyncio.create_task(stream_results(websocket, results_generator))
        
        # Main loop for receiving audio bytes
        while True:
            # CRITICAL FIX: Gracefully handle the disconnect on the receive side
            try:
                message = await websocket.receive_bytes()
                await audio_processor.process_audio(message) 
            except WebSocketDisconnect:
                break # Exit the loop if the client disconnects

    except WebSocketDisconnect:
        print("INFO:     connection closed")
    except Exception as e:
        print(f"ERROR: An error occurred in the WebSocket endpoint: {e}")
    finally:
        # Clean up tasks and resources
        results_task.cancel()
        await audio_processor.close()
        print("INFO: Stream results task cancelled.")


# --- HTML Frontend ---
@app.get("/")
async def get():
    """Serves the HTML frontend page."""
    return HTMLResponse(content=html_content, status_code=200)