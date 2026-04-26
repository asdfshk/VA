import dataclasses
import logging
import time
from dataclasses import dataclass
from typing import Optional

import httpx

from livekit import rtc
from livekit.agents import (
    APIConnectionError,
    APIConnectOptions,
    stt,
)
from livekit.agents.utils import AudioBuffer

logger = logging.getLogger(__name__)


@dataclass
class ParakeetOptions:
    """Configuration options for ParakeetSTT."""
    server_url: str
    language: str


class ParakeetSTT(stt.STT):
    """STT implementation using NVIDIA Nemo Parakeet"""

    def __init__(
        self,
        server_url: str = "http://localhost:8989",
        language: str = 'en',
    ):
        super().__init__(
            capabilities=stt.STTCapabilities(streaming=False, interim_results=False)
        )

        self._opts = ParakeetOptions(
            server_url=server_url,
            language=language,
        )

        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(connect=5.0, read=10.0, write=5.0, pool=5.0),
            limits=httpx.Limits(
                max_connections=20,
                max_keepalive_connections=10,
                keepalive_expiry=120,
            ),
            headers={
                "Content-Type": "application/octet-stream",
                "Connection": "keep-alive",
            },
        )

    def update_options(
        self,
        *,
        server_url: Optional[str] = None,
        language: Optional[str] = None,
    ) -> None:
        """Update STT options.
        
        Args:
            server_url: FastAPI server URL
            language: Language code for speech recognition
        """
        if server_url:
            self._opts.server_url = server_url
        if language:
            self._opts.language = language

    def _sanitize_options(self, *, language: Optional[str] = None) -> ParakeetOptions:
        """Create a copy of options with optional overrides.
        
        Args:
            language: Language override
            
        Returns:
            Copy of options with overrides applied
        """
        options = dataclasses.replace(self._opts)
        if language is not None:
            options.language = language
        return options

    async def _recognize_impl(
        self,
        buffer: AudioBuffer,
        *,
        language: Optional[str],
        conn_options: APIConnectOptions,
    ) -> stt.SpeechEvent:
        try:
            options = self._sanitize_options(language=language)

            combined = rtc.combine_audio_frames(buffer)
            wav_bytes = combined.to_wav_bytes()
            raw_pcm_data = wav_bytes[44:]

            start_time = time.time()

            # Must match the PCM payload (WAV header is stripped). Wrong sample_rate
            # breaks server-side resample + duration (see stt/src/models.py infer()).
            response = await self._client.post(
                f"{options.server_url}/v1/transcribe/parakeet",
                content=raw_pcm_data,
                params={"sample_rate": combined.sample_rate},
            )
            response.raise_for_status()

            result = response.json()
            full_text = result.get("text", "").strip()
            processing_time = time.time() - start_time
            server_processing_time = result.get("processing_time", 0)
            audio_duration = result.get("audio_duration", 0)
            logger.info(
                f"Transcription: {processing_time*1000:.1f}ms total, "
                f"{server_processing_time*1000:.1f}ms server, "
                f"{audio_duration:.3f}s audio, text: {full_text}"
            )

            return stt.SpeechEvent(
                type=stt.SpeechEventType.FINAL_TRANSCRIPT,
                alternatives=[
                    stt.SpeechData(text=full_text or "", language=options.language or "en")
                ],
            )

        except httpx.HTTPStatusError as e:
            logger.error(f"STT HTTP {e.response.status_code}: {e.response.text}")
            raise APIConnectionError() from e
        except httpx.HTTPError as e:
            logger.error(f"STT request error: {e}")
            raise APIConnectionError() from e

    async def aclose(self) -> None:
        await self._client.aclose()