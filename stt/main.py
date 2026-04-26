from __future__ import annotations
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Query, status, Request
from fastapi.middleware.cors import CORSMiddleware

from src.utils import logger
from src.schemas import AudioChunkTranscriptionResponse
from src.models import ParakeetModel


@asynccontextmanager
async def lifespan(app):
    """Load model once per process; free GPU on shutdown."""
    logger.info("Loading Parakeet model...")
    parakeet_model = ParakeetModel()
    app.state.parakeet_model = parakeet_model
    logger.info("Parakeet model loaded and ready")

    try:
        yield
    finally:
        logger.info("Releasing GPU memory")
        parakeet_model.cleanup()


app = FastAPI(
    title="Parakeet-TDT 0.6B v3 STT service",
    version="0.0.1",
    description="High-accuracy English speech-to-text with Parakeet model",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.post(
    "/v1/transcribe/parakeet",
    response_model=AudioChunkTranscriptionResponse,
    summary="Transcribe raw audio data using Parakeet model",
    description="Transcribe raw audio data (16-bit PCM, mono, any sample rate) via request body using Parakeet model"
)
async def transcribe_raw_audio_chunk_parakeet(
    request: Request,
    sample_rate: int = Query(..., description="Sample rate of the audio data")
):
    try:
        model = request.app.state.parakeet_model
        audio_data = await request.body()
        result = model.infer(audio_data, sample_rate)

        return AudioChunkTranscriptionResponse(
            text=result['text'],
            processing_time=result['processing_time'],
            audio_duration=result['audio_duration']
        )

    except Exception as exc:
        logger.exception("Parakeet transcription failed")
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Parakeet transcription failed: {str(exc)}"
        ) from exc