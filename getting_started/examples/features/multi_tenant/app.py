"""
Example: Multi-tenant server — one TACFastAPIServer for several Twilio accounts.

Each account gets its own TAC, with its own credentials, channels and callbacks.
`create_tac_instance_cache` builds an account's TAC the first time a request
for it arrives, caches it, and evicts it once idle.

Tenants are read from `tenants.json` next to this file (or the file named by
TENANTS_FILE). Copy `tenants.example.json` and fill in each account. In
production, look tenants up in your database or secrets store instead.

Env vars:
- TWILIO_VOICE_PUBLIC_DOMAIN (ngrok or similar), shared by every tenant; voice
  is served only when it is set
- TENANTS_FILE (optional)
"""

import json
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI
from pydantic import BaseModel

from tac import TAC, TACConfigurationResult, create_tac_instance_cache, get_logger
from tac.channels.sms import SMSChannel
from tac.channels.voice import VoiceChannel
from tac.channels.voice.conversation_relay.config import ConversationRelayProviderConfig
from tac.models.session import ConversationSession
from tac.models.tac import TACMemoryResponse
from tac.models.voice import VoiceTwiMLOptionsConversationRelay
from tac.server import TACFastAPIServer

load_dotenv()
logger = get_logger(__name__)


class Tenant(BaseModel):
    name: str
    greeting: str
    config: dict[str, object]


tenants_file = Path(os.environ.get("TENANTS_FILE", Path(__file__).with_name("tenants.json")))
tenants = {
    sid: Tenant.model_validate(raw) for sid, raw in json.loads(tenants_file.read_text()).items()
}
voice_public_domain = os.environ.get("TWILIO_VOICE_PUBLIC_DOMAIN")


async def get_tenant_configuration(account_sid: str) -> TACConfigurationResult[Tenant] | None:
    """Look up an account; `None` means it is not a tenant."""
    tenant = tenants.get(account_sid)
    if tenant is None:
        return None
    config = dict(tenant.config)
    if voice_public_domain:
        config["voice_public_domain"] = voice_public_domain
    return TACConfigurationResult(config=config, context=tenant)


def configure_tenant(tac: TAC, account_sid: str, tenant: Tenant) -> None:
    """Register the tenant's channels and callbacks on its new TAC."""
    if voice_public_domain:
        tac.register_channel(
            VoiceChannel(
                tac,
                config=ConversationRelayProviderConfig(
                    default_twiml_options=VoiceTwiMLOptionsConversationRelay(
                        welcome_greeting=tenant.greeting
                    )
                ),
            )
        )
    if tac.is_orchestrator_enabled():
        tac.register_channel(SMSChannel(tac))

    async def on_message_ready(
        message: str,
        context: ConversationSession,
        memory: TACMemoryResponse | None,
    ) -> str:
        return f"[{tenant.name}] You said: {message}"

    tac.on_message_ready(on_message_ready)


tacs = create_tac_instance_cache(
    get_tac_configuration_for_account_sid=get_tenant_configuration,
    configure_tac_instance=configure_tenant,
)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    result = await tacs.warm(list(tenants))
    logger.info(
        "Tenants warmed",
        ready=len(result.ready),
        unknown=len(result.unknown),
        failed=len(result.failed),
    )
    yield
    await tacs.shutdown()


if __name__ == "__main__":
    server = TACFastAPIServer(get_tac=tacs.get_tac, app=FastAPI(lifespan=lifespan))
    server.start()
