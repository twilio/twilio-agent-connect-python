"""
Feature: Outbound Conversations (SMS, RCS, WhatsApp, and Voice)

Demonstrates agent-initiated (outbound) conversations using TAC. Sends an SMS,
RCS message, WhatsApp message, or places a voice call, then handles the full
conversation loop with the OpenAI Agents SDK.

Usage:
    cd getting_started/examples/features
    uv run outbound.py --to +16505551234 --channel sms --message "Hello!"
    uv run outbound.py --to +16505551234 --channel rcs --message "Hello!"
    uv run outbound.py --to whatsapp:+16505551234 --channel whatsapp --message "Hello!"
    uv run outbound.py --to +16505551234 --channel voice
    uv run outbound.py --to +16505551234 --channel voice --welcome-greeting "Hi there!"

    # Send from a non-default sender (must be in TWILIO_PHONE_NUMBERS /
    # TWILIO_RCS_SENDER_IDS / TWILIO_WHATSAPP_NUMBERS)
    uv run outbound.py --to +16505551234 --channel sms --message "Hello!" --from +14440000000
    uv run outbound.py --to +16505551234 --channel voice --from +14440000000

Requires ``OPENAI_API_KEY`` in addition to the usual TAC env vars.
For voice calls, ``TWILIO_VOICE_PUBLIC_DOMAIN`` must also be set (e.g. via ngrok).
For RCS, ``TWILIO_RCS_SENDER_ID`` or ``TWILIO_RCS_SENDER_IDS`` must be set.
For WhatsApp, ``TWILIO_WHATSAPP_NUMBER`` or ``TWILIO_WHATSAPP_NUMBERS`` must be set.
"""

import argparse
import asyncio
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from agents import Agent, Runner, set_tracing_disabled
from dotenv import load_dotenv
from fastapi import FastAPI

from tac import TAC, TACConfig
from tac.channels.messaging import MessagingChannel
from tac.channels.rcs import RCSChannel, RCSChannelConfig
from tac.channels.sms import SMSChannel, SMSChannelConfig
from tac.channels.voice import ConversationRelayProviderConfig, VoiceChannel
from tac.channels.whatsapp import WhatsAppChannel, WhatsAppChannelConfig
from tac.models.outbound import (
    InitiateMessagingConversationOptions,
    InitiateVoiceConversationOptions,
)
from tac.models.session import ConversationSession
from tac.models.tac import TACMemoryResponse
from tac.models.voice import VoiceTwiMLOptionsConversationRelay
from tac.server import TACFastAPIServer

load_dotenv()
set_tracing_disabled(True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Outbound conversations with TAC")
    parser.add_argument(
        "--to",
        required=True,
        help="Destination phone number or address (e.g., whatsapp:+1234567890)",
    )
    parser.add_argument(
        "--channel",
        required=True,
        choices=["sms", "rcs", "whatsapp", "voice"],
        help="Channel (sms, rcs, whatsapp, or voice)",
    )
    parser.add_argument("--message", help="Initial message (required for SMS, RCS, and WhatsApp)")
    parser.add_argument("--welcome-greeting", help="Optional voice welcome greeting")
    parser.add_argument(
        "--from",
        dest="from_",
        help="Optional sender to send from; must be one of the channel's configured senders. "
        "Defaults to the channel's default sender (the first configured one).",
    )
    return parser.parse_args()


SYSTEM_INSTRUCTIONS = (
    "You are a friendly, helpful AI assistant. You initiated this outbound "
    "conversation by reaching out to the customer. When the customer first "
    "speaks (e.g., 'hello?'), introduce yourself and explain why you are "
    "calling -- for example: 'Hi! This is an AI assistant calling on behalf "
    "of Acme Corp about your recent order.' Be conversational and helpful. "
    "You do not have the ability to transfer calls or connect to human agents. "
    "Only offer capabilities you actually have."
)

tac = TAC(config=TACConfig.from_env())
conversation_history: dict[str, list[Any]] = {}

# Create channels based on configuration
sms_channel = SMSChannel(tac, config=SMSChannelConfig(memory_mode="always"))
rcs_channel = (
    RCSChannel(tac, config=RCSChannelConfig(memory_mode="always"))
    if tac.config.rcs_sender_id
    else None
)
whatsapp_channel = (
    WhatsAppChannel(tac, config=WhatsAppChannelConfig(memory_mode="always"))
    if tac.config.whatsapp_number
    else None
)
voice_channel = VoiceChannel(
    tac,
    config=ConversationRelayProviderConfig(
        memory_mode="once",
        # Channel-wide TwiML applied to every call (inbound + outbound).
        default_twiml_options=VoiceTwiMLOptionsConversationRelay(
            voice="en-US-Journey-D",
            welcome_greeting="Hi! How can I help?",
        ),
    ),
)


async def handle_message_ready(
    user_message: str,
    context: ConversationSession,
    memory_response: TACMemoryResponse | None,
) -> str:
    instructions = SYSTEM_INSTRUCTIONS
    if memory_response:
        memory_sections = memory_response.build_memory_prompts()
        if memory_sections:
            instructions += "\n\n" + "\n\n".join(memory_sections)

    agent = Agent(name="Outbound Agent", instructions=instructions)

    history = conversation_history.get(context.conversation_id, [])
    agent_input = history + [{"role": "user", "content": user_message}]

    result = await Runner.run(agent, agent_input)

    conversation_history[context.conversation_id] = result.to_input_list()
    return result.final_output_as(str)


tac.on_message_ready(handle_message_ready)


async def initiate_outbound(args: argparse.Namespace) -> None:
    print(f"\n  Outbound {args.channel.upper()} conversation\n")

    try:
        if args.channel == "sms":
            sms_result = await sms_channel.initiate_outbound_conversation(
                InitiateMessagingConversationOptions(
                    to=args.to, message=args.message, from_=args.from_
                )
            )
            print(f"SMS sent to {args.to} (conversation: {sms_result.conversation_id})")
            print(f"[{sms_result.conversation_id}] Agent: {args.message}")
            print("\nWaiting for replies... (Ctrl+C to exit)\n")

        elif args.channel == "rcs":
            if not rcs_channel:
                print(
                    "Error: RCS requires TWILIO_RCS_SENDER_ID or TWILIO_RCS_SENDER_IDS to be set."
                )
                sys.exit(1)

            rcs_result = await rcs_channel.initiate_outbound_conversation(
                InitiateMessagingConversationOptions(
                    to=args.to, message=args.message, from_=args.from_
                )
            )
            print(f"RCS message sent to {args.to} (conversation: {rcs_result.conversation_id})")
            print(f"[{rcs_result.conversation_id}] Agent: {args.message}")
            print("\nWaiting for replies... (Ctrl+C to exit)\n")

        elif args.channel == "whatsapp":
            if not whatsapp_channel:
                print(
                    "Error: WhatsApp requires TWILIO_WHATSAPP_NUMBER or "
                    "TWILIO_WHATSAPP_NUMBERS to be set."
                )
                sys.exit(1)

            whatsapp_result = await whatsapp_channel.initiate_outbound_conversation(
                InitiateMessagingConversationOptions(
                    to=args.to, message=args.message, from_=args.from_
                )
            )
            print(
                f"WhatsApp message sent to {args.to} "
                f"(conversation: {whatsapp_result.conversation_id})"
            )
            print(f"[{whatsapp_result.conversation_id}] Agent: {args.message}")
            print("\nWaiting for replies... (Ctrl+C to exit)\n")

        elif args.channel == "voice":
            voice_result = await voice_channel.initiate_outbound_conversation(
                InitiateVoiceConversationOptions(
                    to=args.to,
                    # None → the channel's default sender
                    from_=args.from_,
                    # Per-call TwiML overrides for this outbound call. Overrides channel defaults
                    twiml_options=VoiceTwiMLOptionsConversationRelay(
                        welcome_greeting=args.welcome_greeting
                    ),
                )
            )
            print(f"Call placed to {args.to} (SID: {voice_result.call_sid})")
            print("\nConversation in progress... (Ctrl+C to exit)\n")

    except Exception as e:
        print(f"\nFailed to initiate outbound conversation: {e}")
        sys.exit(1)


if __name__ == "__main__":
    args = parse_args()

    if args.channel in ("sms", "rcs", "whatsapp") and not args.message:
        print(f"--message is required for {args.channel.upper()} channel.")
        sys.exit(1)

    # Build messaging channels list from already-created channel instances
    messaging_channels: list[MessagingChannel] = [sms_channel]
    if rcs_channel:
        messaging_channels.append(rcs_channel)
    if whatsapp_channel:
        messaging_channels.append(whatsapp_channel)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        asyncio.create_task(initiate_outbound(args))
        yield

    app = FastAPI(title="TAC Outbound Example", lifespan=lifespan)

    server = TACFastAPIServer(
        tac=tac,
        voice_channel=voice_channel,
        messaging_channels=messaging_channels,
        app=app,
    )

    server.start()
