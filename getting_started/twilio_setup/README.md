# Twilio Setup Wizard

A web-based setup wizard to help you create the Memory Store and Conversation Configuration required for Twilio Agent Connect.

> **Note**: This wizard is optional. You can also create a Memory Store and Conversation Configuration manually through the [Twilio Console](https://1console.twilio.com) if you prefer.

## Overview

Before using TAC, you need to set up two Twilio services:

1. **Memory Store** - Stores conversation memories, observations, and user profiles
2. **Conversation Configuration** - Manages conversations and participants

This wizard automates the creation of these services using your Twilio credentials.

## Prerequisites

You'll need the following from your [Twilio Console](https://1console.twilio.com):

- **Account SID** - Found on your Console dashboard (starts with `AC`)
- **Auth Token** - Found on your Console dashboard
- **API Key SID** - Create at Console > Account > API keys & tokens (starts with `SK`)
- **API Secret** - Shown only once when creating the API key

## Usage

```bash
# From the repository root
make setup
```

Then open http://localhost:8080 in your browser.

## What It Does

1. Validates your Twilio credentials
2. Creates a Memory Store
3. Creates a test Profile with your contact info (for verifying the setup works)
4. Creates a Conversation Configuration
5. Returns the service IDs to add to your `.env` file

The configuration has capture rules for SMS and RCS but none for voice. ConversationRelay already
writes the call transcript to the conversation, and a voice capture rule would make Conversation
Orchestrator transcribe the call a second time, duplicating every entry. Don't add one when you
use ConversationRelay.

## Configuration

| Variable | Default | Purpose |
| --- | --- | --- |
| `TAC_SETUP_PORT` | `8080` | Port to listen on |
| `TAC_SETUP_HOST` | `127.0.0.1` | Bind address. Set to `0.0.0.0` to reach the wizard from outside a container or VM; the page sends credentials over plain HTTP, so only do this on a network you trust. |
