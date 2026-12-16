# Getting Started with Twilio Agent Connect (TAC)

This guide will walk you through setting up and running your first TAC application.

## Prerequisites

1. **Python 3.10+** installed
2. **Twilio account** with a phone number that has both **Voice** and **Messaging** capabilities enabled. Messaging requires [A2P 10DLC registration](https://www.twilio.com/docs/messaging/compliance/a2p-10dlc) for US long-code numbers before the number can send SMS.
3. **API key** for the SDK you're using (e.g., OpenAI API key)
4. **ngrok** or similar tunneling tool for local development

## Step 1: Set Up Twilio Services

You need to create a Twilio Conversation Configuration and Memory Store before using TAC.

**Option 1: Use the Setup Wizard**

Run the interactive wizard to automatically create services:

```bash
make setup
# Open http://localhost:8080 and follow the wizard
```

The wizard will:
- Create a Twilio Conversation Configuration and Memory Store
- Generate a `.env` file with all required credentials

**Option 2: Manual Setup**

Create services manually through the [Twilio Console](https://1console.twilio.com/). For a complete walkthrough — including which credentials to gather, how to configure SMS and Voice webhooks, and step-by-step Console navigation — see the [TAC Quickstart](https://www.twilio.com/docs/conversations/agent-connect/quickstart).

## Step 2: Choose an Example

TAC includes examples for different integration approaches:

### `overview.py` - Framework-Agnostic Pattern

Learn the core pattern for manually extracting and injecting TAC memory into **any** agent framework:
- Works with OpenAI, AWS Bedrock, Azure AI, GCP Vertex AI, custom agents
- Full control over memory formatting and injection
- Uses TAC's official `MemoryPromptBuilder` utility
- **Start here** to understand how TAC memory works

### `partners/` - Partner SDK Examples

Production-ready examples integrating TAC with partner SDKs:
- **`openai_chat_completions.py`**: OpenAI Chat Completions API with automatic memory injection via `with_tac_memory()`
- **`openai_responses_api.py`**: OpenAI Responses API with automatic memory injection
- **`openai_realtime.py`**: Speech-to-speech voice calls bridging Twilio Media Streams to the OpenAI Realtime API
- **`openai_gpt_live.py`**: Speech-to-speech voice calls bridging Twilio Media Streams to OpenAI GPT-Live
- **`aws_bedrock_agent.py`**: AWS Bedrock Agent integration
- **`aws_bedrock_agentcore.py`**: AWS Bedrock AgentCore integration
- **`aws_strands.py`**: AWS Strands agents integration

### `features/` - Feature Examples

- **`voice_streaming.py`**: Stream LLM responses token-by-token for ~40-50% faster time-to-first-audio
- **`handoff.py`**: Hand the conversation off to a human agent via a Twilio Studio Flow (works on voice and SMS)
- **`knowledge.py`**: Answer questions by searching a Twilio Knowledge Base with the knowledge tool (works on voice and SMS)
- **`rcs.py`**: RCS (Rich Communication Services) channel with automatic memory retrieval
- **`whatsapp.py`**: WhatsApp channel with automatic memory retrieval
- **`outbound.py`**: Agent-initiated outbound conversations via SMS, RCS, WhatsApp, or Voice channels
- **`voice_dtmf.py`**: Keypad input over ConversationRelay — collect an account number digit by digit and hand it to the agent as context
- **`voice_call_events.py`**: Answering machine detection, recording, and call disposition on outbound calls — hang up on voicemail, track which calls went unreached
- **`voice_twiml_customization.py`**: Customize ConversationRelay TwiML attributes, channel-wide and per call
- **`chat/`**: Twilio Conversations (Chat) channel examples
- **`relay_only.py`**: ConversationRelay-only mode — get started with voice using just ConversationRelay
- **`multi_tenant/`**: One server answering webhooks for several Twilio accounts, one TAC per account
- **`dashboard/`**: Real-time observation dashboard for monitoring active sessions, message history, and agent context during development

## Step 3: Run an Example

### Configure Environment Variables

```bash
cd getting_started/examples
cp .env.example .env
# Edit .env with your credentials
```

See the **Environment Variables** section below for details.

### Run the Server

`uv run` auto-syncs this repo's default dependency groups (`examples` and
`dev`) on first use — no separate install step required. `load_dotenv()`
walks up from the script's directory, so it'll find
`getting_started/examples/.env` from any working directory.

```bash
uv run getting_started/examples/overview.py
uv run getting_started/examples/partners/openai_chat_completions.py
uv run getting_started/examples/partners/openai_responses_api.py
uv run getting_started/examples/partners/openai_realtime.py
uv run getting_started/examples/partners/openai_gpt_live.py
uv run getting_started/examples/partners/aws_bedrock_agent.py
uv run getting_started/examples/partners/aws_bedrock_agentcore.py
uv run getting_started/examples/partners/aws_strands.py
uv run getting_started/examples/features/voice_streaming.py
uv run getting_started/examples/features/handoff.py
uv run getting_started/examples/features/knowledge.py
uv run getting_started/examples/features/relay_only.py
uv run getting_started/examples/features/multi_tenant/app.py
```

### Expose Your Server

In another terminal, start ngrok:

```bash
ngrok http 8000
# Copy the ngrok URL (e.g., abc123.ngrok.io)
```

Update `TWILIO_VOICE_PUBLIC_DOMAIN` in your `.env` file with the ngrok URL (without `https://`).

Restart the server to pick up the new configuration.

### Configure Twilio Webhooks

Point Twilio at your ngrok URL (replace `abc123.ngrok.io` with yours).

**SMS:**

1. In the [Console](https://1console.twilio.com/), go to **Products & services** > **Conversation Orchestrator** > **Conversation Configurations**.
2. Select your conversation configuration.
3. In the **Overview** tab, click **Edit**.
4. Set **Webhook > Callback method** to `https://abc123.ngrok.io/webhook` with HTTP method `POST`.
5. Click **Save changes**.

**Voice:**

1. In the [Console](https://1console.twilio.com/), go to **Products & services** > **Numbers & senders**.
2. Select your Twilio phone number.
3. Under **Voice configuration**, set the webhook URL to `https://abc123.ngrok.io/twiml` with HTTP method `POST`.

Then text or call your Twilio number.

## Environment Variables

See `examples/.env.example` for all available configuration options. Key variables:

### Required
- `TWILIO_ACCOUNT_SID`: Twilio Account SID
- `TWILIO_AUTH_TOKEN`: Twilio auth token
- `TWILIO_API_KEY`: Twilio API key SID (starts with SK)
- `TWILIO_API_SECRET`: Twilio API key secret

### Required for Voice and SMS Channels, and for Studio handoff from Chat
- `TWILIO_PHONE_NUMBER`: Your Twilio phone number (or set `TWILIO_PHONE_NUMBERS` instead)
- `TWILIO_PHONE_NUMBERS`: For multiple phone numbers, set this comma-separated list (e.g. `+15551234567,+14440000000`) instead of `TWILIO_PHONE_NUMBER`. The first number is the default sender for outbound

### Required for Orchestrator Mode (omit for ConversationRelay-only)
- `TWILIO_CONVERSATION_CONFIGURATION_ID`: Conversation Configuration ID

### Optional (Voice Channel)
- `TWILIO_VOICE_PUBLIC_DOMAIN`: Your ngrok domain (required for voice)
- `TWILIO_INSTANCE_PUBLIC_DOMAIN`: This process's own public hostname, only when running voice on more than one replica; leave unset for a single instance

### Optional (OpenAI Example)
- `OPENAI_API_KEY`: Your OpenAI API key (only needed to run OpenAI examples)

### Optional (Channel-Specific)
- `TWILIO_STUDIO_HANDOFF_FLOW_SID`: Studio Flow SID used by `create_studio_handoff_tool` (required for `features/handoff.py`)
- `TWILIO_KNOWLEDGE_BASE_ID`: ID of an ACTIVE Twilio Knowledge Base (`know_knowledgebase_...`), searched by the knowledge tool (required for `features/knowledge.py`)
- `TWILIO_RCS_SENDER_ID`: RCS Sender ID (required for `features/rcs.py`, or set `TWILIO_RCS_SENDER_IDS` instead)
- `TWILIO_RCS_SENDER_IDS`: For multiple RCS senders, set this comma-separated list instead of `TWILIO_RCS_SENDER_ID`. The first sender is the default sender for outbound
- `TWILIO_WHATSAPP_NUMBER`: WhatsApp-enabled phone number in format `whatsapp:+1234567890` (required for `features/whatsapp.py`, or set `TWILIO_WHATSAPP_NUMBERS` instead)
- `TWILIO_WHATSAPP_NUMBERS`: For multiple WhatsApp numbers, set this comma-separated list (same `whatsapp:+1234567890` format) instead of `TWILIO_WHATSAPP_NUMBER`. The first number is the default sender for outbound
- `TWILIO_CONVERSATIONS_SERVICE_SID`: Conversations Service SID (required for Chat channel examples)

## Next Steps

- Start with `examples/overview.py` to learn the core memory injection pattern
- Try the `examples/partners/` examples for production-ready partner SDK integration
- Customize the agent's behavior by modifying the message handler
- Add tool calling to enable agent actions beyond text responses
- Explore the main [README](../README.md) for advanced features

## AWS and Microsoft connectors

Building AI agents on AWS or Microsoft? Connect them to Twilio's voice, messaging, and conversation context with these dedicated packages:

- **[TAC for AWS](https://github.com/twilio/twilio-agent-connect-aws)** — `StrandsConnector`, `BedrockConnector`, `BedrockAgentCoreConnector` for AWS Strands, Bedrock Agents, and Bedrock AgentCore
- **[TAC for Microsoft](https://github.com/twilio/twilio-agent-connect-microsoft)** — `AgentFrameworkConnector` and `VoiceLiveConnector` for Microsoft Agent Framework, Azure AI Foundry (including Voice Live), and Azure OpenAI
