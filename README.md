---
title: WhisperLiveKit FastAPI (Fine-Tuned Whisper Small)
emoji: 🔥
colorFrom: green
colorTo: blue
sdk: docker
pinned: false
short_description: Minimal ASR web app using a fine-tuned Whisper Small model (AP Hindi dialect).
---

# WhisperLiveKit FastAPI (Minimal ASR)

This is a minimal browser-based ASR app powered by a **fine-tuned Whisper Small** model.

## Use it (Hosted)

Open this URL in **Chrome** (recommended):

https://aadityakshatriya-whisperlivekit-fastapi.hf.space

### Steps
1. Open the link above.
2. When prompted, click **Allow** microphone access.
3. Click **Start**.
4. Speak into your microphone.
5. Watch the **Transcript** update in real time.
6. Click **Stop** when done.

## Notes / Troubleshooting
- If you don’t see transcription, confirm your browser has microphone permission for the site.
- If audio capture fails, try refreshing the page and clicking **Start** again.

## Project layout
- UI: [app/static/index.html](app/static/index.html)
- API/WebSocket server: [app/main.py](app/main.py)

## Run locally (optional)
If you want to run it locally instead of the hosted Space:

```bash
pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 7860
```

Then open:
- http://localhost:7860/
