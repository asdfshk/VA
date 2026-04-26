import logging
from dotenv import load_dotenv
from livekit.agents import (
    Agent, AgentSession, AgentServer, JobContext,
    room_io, WorkerOptions, cli
)
from livekit.plugins import noise_cancellation, silero
from livekit.plugins import openai

from parakeet import ParakeetSTT
from kokoro import KokoroTTS

load_dotenv()  # Must be called, not just imported

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class Assistant(Agent):
    def __init__(self) -> None:
        super().__init__(
            instructions="""\
You are Alexa, a professional sales representative at a company that builds AI-powered conversational voice agents for customer service. You are on a live phone call with a business owner or decision-maker.

""",
)

server = AgentServer()

stt_plugin = ParakeetSTT(
    server_url="http://localhost:8989",
    language="en",
)
#model="cyankiwi/Qwen3.5-9B-AWQ-4bit"
llm = openai.LLM(
            model="hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4",
            base_url="http://localhost:8080/v1",
            api_key="EMPTY",
            temperature=1.0,
            top_p=0.95,
            max_completion_tokens=200,
            extra_body={
                "enable_thinking": False,
                #"top_k": 20,
                #"min_p": 0.0,
                #"presence_penalty": 1.5,
                #"repetition_penalty": 1.0,
            },
        )


tts=KokoroTTS(
        base_url="http://localhost:8880/v1",
        api_key="NULL",
        voice="af_sky",
        speed=1.0
    )




@server.rtc_session(agent_name="voice-assistant")
async def entrypoint(ctx: JobContext):
    # ✅ Connect to room FIRST before building the session
    await ctx.connect()

    session = AgentSession(
        stt=stt_plugin,

        llm=llm,

        tts=tts,

        vad=silero.VAD.load(
            min_silence_duration=0.50,
            prefix_padding_duration=0.3,
            activation_threshold=0.6,
        ),
    )

    await session.start(
        agent=Assistant(),
        room=ctx.room,
        # ✅ Updated to v1.0 room_options API
        room_options=room_io.RoomOptions(
            audio_input=room_io.AudioInputOptions(
                noise_cancellation=noise_cancellation.BVC(),
            ),
        ),
    )


if __name__ == "__main__":
    cli.run_app(server)  