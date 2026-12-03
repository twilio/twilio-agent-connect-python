---
name: e2e
description: Run TAC's live end-to-end suite locally against real Twilio (a customer number texts the agent number through Conversation Orchestrator and a tunnel the user runs) and report the run in chat. Use when the user asks to run e2e tests, test features end to end, or check that TAC works against real Twilio.
argument-hint: "[pytest -k expression, e.g. overview]"
allowed-tools: Read, Grep, Glob, Bash(uv run python .claude/skills/e2e/check_env.py), Bash(make e2e:*), Bash(git branch:*), Bash(git rev-parse:*), Bash(git status:*)
---

# Run the live e2e suite

Read `e2e/README.md` once if you haven't: it has the setup and the known behavior of the
suite. `make e2e` runs examples from `getting_started/examples` unchanged on a local
port, one per test, texts and calls the agent number from the customer number and
waits for the replies: SMS replies from the Messages API, voice replies from the call's
turns in the CO conversation. Each run sends a few real SMS and places a short call (a
few cents).

The user runs ngrok or a similar tunneling tool themselves. Neither the suite nor you
start, stop or check it.

If the customer number is on the agent's account, the agent replying twice to each
SMS is expected (see "Known behavior" in the README); tests match on the first reply.

`$ARGUMENTS`, if given, selects tests: pass it as `E2E_ARGS="-k '<expression>'"`. Keep the
inner quotes: Make expands `E2E_ARGS` unquoted, so without them a multi-word expression
such as `overview and not voice` reaches pytest split into separate arguments.

## 1. Check the env files

```bash
uv run python .claude/skills/e2e/check_env.py
```

It prints variable names, never values. Never print or echo an env file yourself.

- **`getting_started/examples/.env` not found or incomplete**: the examples aren't set up.
  Point the user to `getting_started/README.md` and name the missing variables.
- **`e2e/.env` not found or incomplete**: tell the user to
  `cp e2e/.env.example e2e/.env` and fill in the customer number and the credentials of
  the account it is on (the README explains the choice of account).

The user fills in the values; don't create the files or write values into them yourself.
Continue only when every line is `OK` (exit code 0).

The check reads only the files, but variables already set in the shell take precedence
over them when the tests and examples run. If the check passes and the run behaves as if
it used other values, ask the user whether their shell sets any `TWILIO_*` or
`E2E_CUSTOMER_*` variables.

## 2. Run

```bash
make e2e E2E_ARGS="-k '<expression>'"   # or plain `make e2e` with no arguments
```

It takes about 30 seconds. Use a 10 minute timeout. Note the start time.

For a failure, read the pytest output:

| What you see | Likely cause |
|---|---|
| Fixture error before any test | A variable is missing; the message names it |
| Test FAILED with `Port ... is already in use` | Something else (often the user's own example server) holds the port; ask the user to stop it |
| Test FAILED with `... exited with code ...` or `did not listen` | The example didn't start: its traceback is under "Captured stdout/stderr" |
| Twilio error when texting or calling (20003, 21606, 21215, ...) | The `E2E_CUSTOMER_*` credentials are wrong, the customer number isn't on that account or can't text or call, or the account's Geo Permissions block the agent number (21215); the traceback has Twilio's error |
| `No SMS from ... containing ...` after the timeout | No reply was delivered: most often the tunnel isn't running or doesn't forward the domain to the port, or the CO configuration's status callback isn't `https://<domain>/webhook`. Ask the user to check it, and the Twilio Console Debugger for webhook errors (11200) |
| `No call from ... reached the agent` | The call didn't reach the agent number: the traceback or the customer account's call log has Twilio's error |
| `No turn by <agent number> containing ...` after the timeout | The call connected but no reply was recorded: most often the agent number's voice webhook isn't `https://<domain>/twiml`, or the tunnel doesn't forward to the port. The message lists the turns CO recorded so far; check the Debugger for 11200 on `/twiml` |
| Traceback from TAC in the output | TAC got the webhook and failed: likely a TAC bug |
| Reply text differs from the expectation | Behavior change in TAC or in the example the test runs |

In the Debugger, only 11200 errors from during this run count. With the customer number
on the agent's account, each passing test also leaves one: the second webhook of the
double reply reaches the example after the test has stopped it. 11200s from after a test
finished are that, not a failure.

Separate "TAC bug" from "setup or Twilio problem". Don't edit SDK code to make a test
pass; if you find a TAC bug, describe it and ask before fixing.

## 3. Report

Finish with a report in chat, not a file. Take results from the pytest output (durations
from its "slowest durations" list, the `call` line per test) and the branch from
`git branch --show-current` / `git rev-parse --short HEAD` / `git status --short`. Keep it
factual: no secrets. Layout:

**E2E run <YYYY-MM-DD HH:MM>**: <N passed, N failed, N errors> in <duration>s
on `<branch>` @ `<short sha>` (<uncommitted changes, if any>).

| Test | Feature | Result | Time | Notes |
|---|---|---|---|---|
| `test_...` | <the test docstring: example path and what it checks> | pass / FAIL / error | 4.1s | |

**Failures** (omit when everything passed): per failing test, what was expected, what
happened, the likely cause, whether it's a TAC bug or a setup/Twilio problem, and the next
step.

If the user asks to add a test, follow "Adding a test" in `e2e/README.md`.
