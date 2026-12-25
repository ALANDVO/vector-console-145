"""FastAPI server for vector-console-145 LLM inference server."""

from fastapi import FastAPI

app = FastAPI(title="vector-console-145", version="0.1.0")


@app.get("/v1/models", response_model=None)
async def list_models():
    """List available ML models.

    Returns:
        JSON dict with model metadata including name, type, and parameters.
    """
    return {
        "data": [
            {
                "id": "qwen3.8-flash-next-oq4e-mtp",
                "object": "model",
                "created": 1730000000,
                "owned_by": "alan",
            },
            {
                "id": "qwen3.6-35b-a3b-oq4-mtp",
                "object": "model",
                "created": 1730000000,
                "owned_by": "alan",
            },
        ]
    }
