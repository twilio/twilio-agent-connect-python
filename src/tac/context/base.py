import platform
from enum import Enum
from typing import Any, get_args

import httpx
from pydantic import BaseModel, ValidationError
from pydantic_core.core_schema import ErrorType

from tac import __version__
from tac.core.logging import _tac_bound_logger

# Built-in pydantic messages come from the schema. Validator-raised ones can repeat the input.
_SCHEMA_MESSAGE_TYPES = frozenset(get_args(ErrorType)) - {"value_error", "assertion_error"}


def _field_names() -> set[str]:
    """Field names and aliases of every loaded pydantic model."""
    names: set[str] = set()
    models: list[type[BaseModel]] = [BaseModel]
    while models:
        model = models.pop()
        models.extend(model.__subclasses__())
        for name, field in model.model_fields.items():
            names.add(name)
            names.update(a for a in (field.alias, field.validation_alias) if isinstance(a, str))
    return names


def _location(loc: tuple[str | int, ...], field_names: set[str]) -> str:
    """List indexes and field names; anything else, such as a dict key, can be caller data."""
    return ".".join(
        str(part) if isinstance(part, int) or part in field_names else "*" for part in loc
    )


def describe_error(error: Exception) -> str:
    """Describe a failed API call for logs without request or response content.

    HTTP errors give the method, path, status code and Twilio error code.
    Validation errors give each field location and, for built-in checks, the message;
    validator messages and dict keys can repeat the input, so they're left out.
    """
    if isinstance(error, ValidationError):
        field_names = _field_names()
        return "; ".join(
            f"{_location(err['loc'], field_names)}: "
            f"{err['msg'] if err['type'] in _SCHEMA_MESSAGE_TYPES else err['type']}"
            for err in error.errors(include_input=False, include_url=False)
        )
    if not isinstance(error, httpx.HTTPError):
        return f"{type(error).__name__}: {error}"
    try:
        request = error.request
    except RuntimeError:
        return type(error).__name__
    description = f"{request.method} {request.url.path}"
    if not isinstance(error, httpx.HTTPStatusError):
        return f"{description}: {type(error).__name__}: {error}"
    description += f": status {error.response.status_code}"
    try:
        code = error.response.json().get("code")
    except Exception:
        code = None
    if isinstance(code, int) and not isinstance(code, bool):
        description += f", Twilio error code {code}"
    return description


def error_log_fields(error: Exception) -> dict[str, Any]:
    """Log fields for a caught error, as the TypeScript SDK's `errorLogFields` gives.

    A failed API call or validation is described by `describe_error` and logged
    without its traceback, which would repeat the request, response or input.
    Any other error keeps its message and traceback.
    """
    if isinstance(error, (httpx.HTTPError, ValidationError)):
        return {"error": describe_error(error), "exc_info": False}
    return {"error": str(error), "exc_info": True}


class PartnerConnector(Enum):
    """Closed set of partner connectors allowed to identify themselves in the User-Agent.

    Partner packages built on top of TAC (e.g. ``tac_aws``, ``tac_azure``,
    ``tac_google``) select a value from this enum and pass it to
    :func:`register_partner_connector`. The enum is intentionally closed so
    that customers cannot set arbitrary User-Agent values. Adding a new
    partner connector requires a release of core TAC.

    Each value is a ``(package_name, connector_name)`` tuple. The package name
    becomes a User-Agent product token and the connector name becomes a
    comment, producing e.g. ``tac-azure/0.1.0 (AgentFrameworkConnector)``.
    """

    AWS_STRANDS = ("tac-aws", "StrandsConnector")
    AWS_BEDROCK = ("tac-aws", "BedrockConnector")
    AWS_AGENTCORE = ("tac-aws", "BedrockAgentCoreConnector")
    AZURE_AGENT_FRAMEWORK = ("tac-azure", "AgentFrameworkConnector")
    AZURE_VOICE_LIVE = ("tac-azure", "VoiceLiveConnector")
    GOOGLE_ADK_AGENT_ENGINE = ("tac-google", "ADKAgentEngineConnector")
    GOOGLE_STUDIO_AGENT_ENGINE = ("tac-google", "StudioAgentEngineConnector")
    GOOGLE_CX_AGENT_STUDIO = ("tac-google", "CXAgentStudioConnector")
    GOOGLE_CONVERSATIONAL_AGENTS = ("tac-google", "ConversationalAgentsConnector")

    @property
    def package_name(self) -> str:
        return self.value[0]

    @property
    def connector_name(self) -> str:
        return self.value[1]


class BaseAPIClient:
    """Base client for Twilio API interactions with shared HTTP client logic."""

    def __init__(
        self,
        api_key: str,
        api_secret: str,
        region: str | None = None,
    ) -> None:
        """
        Initialize the base API client.

        Args:
            api_key: Twilio API Key SID for authentication
            api_secret: Twilio API Key Secret for authentication
            region: Optional Twilio region (e.g., 'au1', 'ie1')
        """
        self.api_key = api_key
        self.api_secret = api_secret
        self.region = region
        self._partner_connector: PartnerConnector | None = None
        self._partner_package_version: str | None = None
        self.logger = _tac_bound_logger(self.__class__.__name__)

    @staticmethod
    def _build_base_url(product: str, region: str | None) -> str:
        if region:
            return f"https://{product}.{region}.twilio.com"
        return f"https://{product}.twilio.com"

    def _set_partner_connector(self, connector: PartnerConnector, package_version: str) -> None:
        """Tag this client with a partner connector identifier.

        Not part of the public API — partner packages should call
        :func:`register_partner_connector` on the :class:`~tac.TAC` instance.
        """
        if not isinstance(connector, PartnerConnector):
            raise TypeError(
                f"connector must be a PartnerConnector enum value, got {type(connector).__name__}"
            )
        self._partner_connector = connector
        self._partner_package_version = package_version

    def _get_user_agent(self) -> str:
        """Generate User-Agent header following Twilio SDK conventions."""
        os_name = platform.system()
        os_arch = platform.machine()
        python_version = platform.python_version()
        user_agent = (
            f"twilio-agent-connect-python/{__version__} "
            f"({os_name} {os_arch}) Python/{python_version}"
        )
        if self._partner_connector is not None and self._partner_package_version is not None:
            user_agent += (
                f" {self._partner_connector.package_name}/{self._partner_package_version} "
                f"({self._partner_connector.connector_name})"
            )
        return user_agent

    def _get_client(self) -> httpx.AsyncClient:
        """Create a new httpx.AsyncClient for each request to avoid event loop issues."""
        return httpx.AsyncClient(
            auth=(self.api_key, self.api_secret),
            headers={"User-Agent": self._get_user_agent()},
            timeout=30.0,
            follow_redirects=True,
        )

    def _get_sync_client(self) -> httpx.Client:
        """Create a new synchronous httpx.Client."""
        return httpx.Client(
            auth=(self.api_key, self.api_secret),
            headers={"User-Agent": self._get_user_agent()},
            timeout=30.0,
            follow_redirects=True,
        )
