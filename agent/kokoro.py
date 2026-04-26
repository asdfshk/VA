from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass
from typing import Any, Dict, Literal, Optional

import httpx
import openai

from livekit.agents import (
    APIConnectionError,
    APIConnectOptions,
    APIStatusError,
    APITimeoutError,
    tokenize,
    tts,
    utils,
)
from livekit.agents.types import (
    DEFAULT_API_CONNECT_OPTIONS,
    NOT_GIVEN,
    NotGivenOr,
)
from livekit.agents.utils import is_given


# ---------------------------------------------------------------------------
# Clause-level tokenizer: splits on commas, semicolons, colons, em-dashes,
# and sentence-ending punctuation — so TTS can start speaking before the LLM
# finishes generating a long sentence.
# ---------------------------------------------------------------------------

_CLAUSE_RE = re.compile(r'(?<=[a-zA-Z])([,;:\u2014.!?])\s+')


def _split_clauses(text: str) -> list[str]:
    parts = _CLAUSE_RE.split(text)
    clauses: list[str] = []
    i = 0
    while i < len(parts):
        clause = parts[i]
        if i + 1 < len(parts) and parts[i + 1] in ',;:\u2014.!?':
            clause += parts[i + 1]
            i += 2
        else:
            i += 1
        clause = clause.strip()
        if clause:
            clauses.append(clause)
    return clauses


class ClauseTokenizer(tokenize.SentenceTokenizer):
    """Splits streaming text at clause boundaries instead of full sentences.

    Plugs into LiveKit's StreamAdapter the same way the NLTK/BlingFire
    sentence tokenizers do, but fires chunks sooner.
    """

    def __init__(
        self,
        *,
        min_clause_len: int = 5,
        stream_context_len: int = 4,
    ) -> None:
        super().__init__()
        self._min_clause_len = min_clause_len
        self._stream_context_len = stream_context_len

    def tokenize(self, text: str, *, language: str | None = None) -> list[str]:
        clauses = _split_clauses(text)
        merged: list[str] = []
        buff = ""
        for clause in clauses:
            buff = f"{buff} {clause}" if buff else clause
            if len(buff) >= self._min_clause_len:
                merged.append(buff)
                buff = ""
        if buff:
            merged.append(buff)
        return merged

    def stream(self, *, language: str | None = None) -> tokenize.SentenceStream:
        return tokenize.BufferedSentenceStream(
            tokenizer=_split_clauses,
            min_token_len=self._min_clause_len,
            min_ctx_len=self._stream_context_len,
        )

logger = logging.getLogger(__name__)

TTS_SAMPLE_RATE = 24000
TTS_CHANNELS = 1

# Text-to-Speech model types
TTSModels = Literal[
    "tts-1", 
]

# Text-to-Speech voice options
TTSVoices = Literal[
    "af_heart",
    "af_bella",
    "am_adam"
]

@dataclass
class KokoroTTSOptions:
    """Configuration options for KokoroTTS."""
    model: TTSModels | str
    voice: TTSVoices | str
    speed: float


class KokoroTTS(tts.TTS):
    """TTS implementation using Kokoro API."""
    
    def __init__(
        self,
        base_url: str = "http://localhost:8000",
        api_key: str = "sk-kokoro",
        model: TTSModels | str = "tts-1",
        voice: TTSVoices | str = "af_bella",
        speed: float = 1.0,
        client: Optional[openai.AsyncClient] = None,
    ) -> None:
        """Initialize the KokoroTTS instance.
        
        Args:
            base_url: URL of the Kokoro FastAPI server
            api_key: API key for the Kokoro server
            model: TTS model to use
            voice: Voice to use for synthesis
            speed: Speech speed multiplier
            client: Optional pre-configured OpenAI AsyncClient
        """
        logger.info(f"Using Kokoro TTS API URL: {base_url}")

        super().__init__(
            capabilities=tts.TTSCapabilities(
                streaming=True,
            ),
            sample_rate=TTS_SAMPLE_RATE,
            num_channels=TTS_CHANNELS,
        )

        self._opts = KokoroTTSOptions(
            model=model,
            voice=voice,
            speed=speed,
        )

        self._client = client or openai.AsyncClient(
            max_retries=0,
            api_key=api_key,
            base_url=base_url,
            http_client=httpx.AsyncClient(
                timeout=httpx.Timeout(connect=15.0, read=5.0, write=5.0, pool=5.0),
                follow_redirects=True,
                limits=httpx.Limits(
                    max_connections=50,
                    max_keepalive_connections=50,
                    keepalive_expiry=120,
                ),
            ),
        )

    def update_options(
        self,
        *,
        model: NotGivenOr[TTSModels | str] = NOT_GIVEN,
        voice: NotGivenOr[TTSVoices | str] = NOT_GIVEN,
        speed: NotGivenOr[float] = NOT_GIVEN,
    ) -> None:
        """Update TTS options.
        
        Args:
            model: TTS model to use
            voice: Voice to use
            speed: Speech speed multiplier
        """
        if is_given(model):
            self._opts.model = model
        if is_given(voice):
            self._opts.voice = voice
        if is_given(speed):
            self._opts.speed = speed

    def synthesize(
        self,
        text: str,
        *,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
    ) -> "KokoroTTSStream":
        """Synthesize speech from text.
        
        Args:
            text: Text to synthesize
            conn_options: Connection options
            
        Returns:
            Stream of audio chunks
        """
        return KokoroTTSStream(
            tts=self,
            input_text=text,
            conn_options=conn_options,
            opts=self._opts,
            client=self._client,
        )
        
    def stream(self, *, conn_options=DEFAULT_API_CONNECT_OPTIONS):
        return tts.StreamAdapter(
            tts=self,
            sentence_tokenizer=ClauseTokenizer(),
        ).stream(conn_options=conn_options)


class KokoroTTSStream(tts.ChunkedStream):
    """Stream implementation for KokoroTTS."""
    
    def __init__(
        self,
        *,
        tts: KokoroTTS,
        input_text: str,
        conn_options: APIConnectOptions,
        opts: KokoroTTSOptions,
        client: openai.AsyncClient,
    ) -> None:
        """Initialize the stream.
        
        Args:
            tts: TTS instance
            input_text: Text to synthesize
            conn_options: Connection options
            opts: TTS options
            client: OpenAI AsyncClient
        """
        super().__init__(tts=tts, input_text=input_text, conn_options=conn_options)
        self._client = client
        self._opts = opts

    async def _run(self, output_emitter) -> None:
        request_id = utils.shortuuid()

        try:
            output_emitter.initialize(
                request_id=request_id,
                sample_rate=TTS_SAMPLE_RATE,
                num_channels=TTS_CHANNELS,
                mime_type="audio/pcm",
            )
        except RuntimeError:
            return  # emitter already closed/initialized upstream, bail cleanly

        try:
            logger.info("Kokoro -> converting text to audio")
            start_time = time.time()

            async with self._client.audio.speech.with_streaming_response.create(
                input=self.input_text,
                model=self._opts.model,
                voice=self._opts.voice,
                response_format="pcm",
                speed=self._opts.speed,
                timeout=httpx.Timeout(
                    connect=self._conn_options.timeout,
                    read=30.0,
                    write=5.0,
                    pool=5.0,
                ),
            ) as stream:
                async for data in stream.iter_bytes():
                    output_emitter.push(data)  # raw PCM bytes directly

            logger.info(f"Kokoro TTS completed in {(time.time()-start_time)*1000:.1f}ms")

        except openai.APITimeoutError:
            raise APITimeoutError()
        except openai.APIStatusError as e:
            raise APIStatusError(
                e.message,
                status_code=e.status_code,
                request_id=e.request_id,
                body=e.body,
            )
        except Exception as e:
            raise APIConnectionError() from e
        finally:
            try:
                output_emitter.end_input()  # signals end of stream to the emitter
            except RuntimeError:
                pass