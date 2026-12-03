"""Check that the env files have every variable the e2e suite needs.

Usage:
    uv run python .claude/skills/e2e/check_env.py

The examples under test read `getting_started/examples/.env` (the agent side);
`e2e/.env` has the customer side: its number and its account's credentials.
Prints variable names, never their values.
"""

from __future__ import annotations

import sys
from pathlib import Path

from dotenv import dotenv_values

REPO_ROOT = Path(__file__).resolve().parents[3]
REQUIRED = {
    "getting_started/examples/.env": [
        "TWILIO_ACCOUNT_SID",
        "TWILIO_AUTH_TOKEN",
        "TWILIO_API_KEY",
        "TWILIO_API_SECRET",
        "TWILIO_PHONE_NUMBER",
        "TWILIO_CONVERSATION_CONFIGURATION_ID",
        "TWILIO_VOICE_PUBLIC_DOMAIN",
    ],
    "e2e/.env": [
        "E2E_CUSTOMER_NUMBER",
        "E2E_CUSTOMER_ACCOUNT_SID",
        "E2E_CUSTOMER_API_KEY",
        "E2E_CUSTOMER_API_SECRET",
    ],
}
HINTS = {
    "getting_started/examples/.env": "set up the examples first (getting_started/README.md)",
    "e2e/.env": "copy e2e/.env.example to e2e/.env and fill in the customer side",
}


def main() -> int:
    failed = False
    for name, required in REQUIRED.items():
        path = REPO_ROOT / name
        if not path.is_file():
            print(f"FAIL {name} not found: {HINTS[name]}")
            failed = True
            continue
        values = dotenv_values(path)
        missing = [var for var in required if not values.get(var)]
        if missing:
            print(f"FAIL {name} is missing: {', '.join(missing)}")
            failed = True
        else:
            print(f"OK   {name} has {', '.join(required)}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
