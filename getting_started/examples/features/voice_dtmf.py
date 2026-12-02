"""
Feature: DTMF keypresses over ConversationRelay

Collects an account number from the keypad (`#` submits, `*` clears) and
answers on the spot, without waiting for the caller to say anything. The
confirmed number stays available to the message handler for later turns.

Twilio sends one `dtmf` message per keypress and never batches them, so
buffering multi-digit entries is the handler's job. `dtmf_detection=True`
turns the events on; without it Twilio sends nothing.

A keypress can also be the caller's first input, before they say anything.
TAC initializes the conversation on it just as it would on a prompt, so
`conversation_id` and `send_response` work right away.

Required env vars: TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN, TWILIO_API_KEY,
TWILIO_API_SECRET, TWILIO_PHONE_NUMBER, TWILIO_VOICE_PUBLIC_DOMAIN
"""

from dotenv import load_dotenv

from tac import TAC, TACConfig
from tac.channels.voice import (
    ConversationRelayProviderConfig,
    DtmfEvent,
    VoiceChannel,
    VoiceTwiMLOptionsConversationRelay,
)
from tac.models.session import ConversationSession
from tac.models.tac import TACMemoryResponse
from tac.server import TACFastAPIServer

load_dotenv()

ACCOUNT_NUMBER_LENGTH = 8

# Keyed by conversation id, cleared in on_call_ended when the call tears down.
buffers: dict[str, str] = {}
account_numbers: dict[str, str] = {}

tac = TAC(config=TACConfig.from_env())


async def handle_message_ready(
    user_message: str,
    context: ConversationSession,
    memory_response: TACMemoryResponse | None,
) -> str:
    account_number = account_numbers.get(context.conversation_id)
    if account_number:
        return f"Thanks, I have account {account_number} on file. You said: {user_message}"
    return f"You said: {user_message}. You can also type your account number, then press pound."


tac.on_message_ready(handle_message_ready)

voice_channel = VoiceChannel(
    tac,
    config=ConversationRelayProviderConfig(
        default_twiml_options=VoiceTwiMLOptionsConversationRelay(
            dtmf_detection=True,
            welcome_greeting=(
                "Hello! Type your account number followed by the pound key, "
                "or just tell me what you need."
            ),
            # Lets a keypress barge in while the agent is speaking.
            interruptible="any",
        ),
    ),
)


async def handle_dtmf(event: DtmfEvent) -> None:
    conv_id = event.conversation_id
    if conv_id is None:
        return

    buffer = buffers.get(conv_id, "")

    if event.digit == "*":
        buffers.pop(conv_id, None)
        await voice_channel.send_response(conv_id, "Cleared. Go ahead and start over.")
        return

    if event.digit == "#":
        if len(buffer) != ACCOUNT_NUMBER_LENGTH:
            await voice_channel.send_response(
                conv_id,
                f"That was {len(buffer)} digits. Account numbers are "
                f"{ACCOUNT_NUMBER_LENGTH}. Press star to clear and try again.",
            )
            return

        account_numbers[conv_id] = buffer
        buffers.pop(conv_id, None)
        await voice_channel.send_response(
            conv_id, f"Got it, account {' '.join(buffer)}. How can I help?"
        )
        return

    # Skip the A-D keys.
    if event.digit not in "0123456789":
        return

    buffers[conv_id] = buffer + event.digit


# Per-call state lives on the instance holding the call's WebSocket, so clean
# it up in on_call_ended, which fires at teardown on that instance. In
# orchestrated mode tac.on_conversation_ended can fire on another replica (the
# state here would never be cleared) or before the call is over.
async def handle_call_ended(session: ConversationSession) -> None:
    buffers.pop(session.conversation_id, None)
    account_numbers.pop(session.conversation_id, None)


voice_channel.on_dtmf(handle_dtmf)
voice_channel.on_call_ended(handle_call_ended)


if __name__ == "__main__":
    server = TACFastAPIServer(tac=tac, voice_channel=voice_channel)
    server.start()
