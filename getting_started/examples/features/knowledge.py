"""
Feature: Knowledge Base Search

Demonstrates TAC's knowledge tool letting an LLM agent answer questions by
searching a Twilio Knowledge Base. Works on voice and SMS.

Requires ``TWILIO_KNOWLEDGE_BASE_ID`` in addition to the usual TAC env vars —
see ``.env.example``. The knowledge base must be ACTIVE.
"""

from typing import Any

from agents import Agent, FunctionTool, Runner, set_tracing_disabled
from dotenv import load_dotenv

from tac import TAC, TACConfig
from tac.channels.sms import SMSChannel, SMSChannelConfig
from tac.channels.voice import ConversationRelayProviderConfig, VoiceChannel
from tac.context.knowledge import KnowledgeClient
from tac.models.session import ConversationSession
from tac.models.tac import TACMemoryResponse
from tac.server import TACFastAPIServer
from tac.tools.knowledge import create_knowledge_tool

load_dotenv()
set_tracing_disabled(True)

tac = TAC(config=TACConfig.from_env())

# TAC creates the knowledge client only when TWILIO_KNOWLEDGE_BASE_ID is set.
if tac.knowledge_client is None or tac.config.knowledge_base_id is None:
    raise RuntimeError(
        "TWILIO_KNOWLEDGE_BASE_ID is required to run the knowledge example. "
        "Set it in your .env (see .env.example)."
    )
knowledge_client: KnowledgeClient = tac.knowledge_client
knowledge_base_id: str = tac.config.knowledge_base_id

SYSTEM_INSTRUCTIONS = (
    "You are a customer service agent speaking with a user over voice or SMS. "
    "Keep responses short and conversational — a sentence or two. "
    "Do not use markdown, asterisks, bullets, or emojis; your words will be "
    "spoken aloud or sent as plain text. "
    "When the user asks a question, search the knowledge base before answering. "
    "If it has nothing relevant, say you don't know rather than guessing."
)

conversation_history: dict[str, list[Any]] = {}

# The tool is the same for every conversation, so build it once, on first use.
_knowledge_tool: FunctionTool | None = None


async def get_knowledge_tool() -> FunctionTool:
    global _knowledge_tool
    if _knowledge_tool is None:
        # Without name and description, the tool takes them from the knowledge
        # base (one API call). Pass both to skip that call.
        tool = await create_knowledge_tool(knowledge_client, knowledge_base_id, top_k=3)
        _knowledge_tool = tool.to_openai_agents_sdk_tool()
    return _knowledge_tool


async def handle_message_ready(
    user_message: str,
    context: ConversationSession,
    memory_response: TACMemoryResponse | None,
) -> str:
    agent = Agent(
        name="Customer Service Agent",
        instructions=SYSTEM_INSTRUCTIONS,
        tools=[await get_knowledge_tool()],
    )

    history = conversation_history.get(context.conversation_id, [])
    agent_input = history + [{"role": "user", "content": user_message}]

    result = await Runner.run(agent, agent_input)

    conversation_history[context.conversation_id] = result.to_input_list()
    return result.final_output_as(str)


voice_channel = VoiceChannel(tac, config=ConversationRelayProviderConfig())
sms_channel = SMSChannel(tac, config=SMSChannelConfig())

tac.on_message_ready(handle_message_ready)


if __name__ == "__main__":
    server = TACFastAPIServer(
        tac=tac, voice_channel=voice_channel, messaging_channels=[sms_channel]
    )
    server.start()
