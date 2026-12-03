# Live end-to-end tests

These tests run the examples in `getting_started/examples` unchanged against real
Twilio. A second Twilio number plays the customer: the test sends SMS from it to the
agent number, and the example's reply travels back through Conversation Orchestrator,
a public tunnel and the example running locally.

```
customer number ──SMS──► Twilio ──► CO webhook ──► tunnel ──► example (local TAC server)
      ▲                                                                   │
      └──────────── test polls the Messages API for the reply ◄───────────┘
```

They are not part of `make test` or CI. Each run sends a handful of real SMS,
which costs a few cents.

## Setup

The examples run as a user would run them, with their own env file. Set them up first
(`getting_started/README.md`): `getting_started/examples/.env` needs the usual TAC
variables (`TWILIO_ACCOUNT_SID`, `TWILIO_AUTH_TOKEN`, `TWILIO_API_KEY`,
`TWILIO_API_SECRET`, `TWILIO_PHONE_NUMBER`, `TWILIO_CONVERSATION_CONFIGURATION_ID`) and
`TWILIO_VOICE_PUBLIC_DOMAIN`, the public domain your tunnel forwards. The Conversation
Orchestrator configuration's status callback must be `https://<domain>/webhook`, and its
SMS capture rules must cover the agent number.

The suite adds one variable of its own, in `e2e/.env` (gitignored):

```bash
cp e2e/.env.example e2e/.env
```

- `E2E_CUSTOMER_NUMBER`: a second number on the **same account**. It needs no webhook and
  must not be `TWILIO_PHONE_NUMBER`. See "Known behavior" below for what sharing the
  account does.

You also need **ngrok** or a similar tunneling tool, running before the suite and
forwarding that domain to the examples' port (`TWILIO_SERVER_PORT`, default 8000), for
example `ngrok http --url=<domain> 8000`. The suite doesn't start or check it. Stop
anything else using that port.

## Run

With the tunnel running, in Claude Code run `/e2e` (optionally `/e2e <name>` to select
tests). It checks both env files, runs the suite and reports the run in chat. Without
Claude:

```bash
make e2e
```

Pass extra pytest arguments with `E2E_ARGS`, for example `E2E_ARGS="-k overview"`. Quote a
multi-word expression inside it (`E2E_ARGS="-k 'overview and not voice'"`): Make expands
`E2E_ARGS` unquoted.

## Layout

- `harness/example.py`: runs an example from `getting_started/examples` unchanged, in its
  own process, as the agent. It reads `getting_started/examples/.env` itself, just as when
  you run it by hand.
- `harness/customer.py`: sends SMS from the customer number and polls for replies.
- `test_examples.py`: one test per example. Each test names its example by its path from
  the repo root, in its docstring and in its `run_example(...)` call. Only examples that
  answer SMS without an LLM are covered (for now `overview.py`).

## Known behavior: the agent replies twice

Twilio keeps one Message record per side of an SMS that is on your account. A real
customer's phone isn't on your account, so their SMS to the agent is one `inbound`
record. The customer number here is on the same account, so each SMS from it is two
records with the same From and To: the customer side's `outbound-api` and the agent
side's `inbound`. CO's SMS capture rules match on From and To, not direction, so both
match `* → agent number`, CO adds two communications, and the agent replies twice. A
real phone gets one reply.

Tests match on the first reply, so they pass. The second webhook usually reaches the
example after the test has stopped it, so a passing run also leaves a webhook error
(11200) in the Twilio Console Debugger. A customer number on another account or a
subaccount would avoid both.

## Adding a test

Each test runs one example. Add it to `test_examples.py`: call
`run_example("getting_started/examples/<file>.py")` with the example's path from the repo
root, then drive the customer with `customer.send_sms()` / `customer.wait_for_sms()`.
Include the `nonce` fixture in every message so the test only matches its own replies.
Start the docstring with the example's path, then one line on what it checks: the `/e2e`
report uses it as the feature description. Only examples that answer SMS without an LLM
can be asserted exactly.
