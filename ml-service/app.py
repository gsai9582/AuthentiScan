import os
import uvicorn
from main import app

try:
    import gradio as gr

    with gr.Blocks(title="AuthentiScan AI API") as demo:
        gr.Markdown("# AuthentiScan AI — Deepfake Detection API")
        gr.Markdown("FastAPI backend is running. Endpoints: `/health`, `/predict/video`, `/predictions`.")

    app = gr.mount_gradio_app(app, demo, path="/ui")
except ImportError:
    pass

if __name__ == "__main__":
    port = int(os.getenv("PORT", "7860"))
    uvicorn.run(app, host="0.0.0.0", port=port)
