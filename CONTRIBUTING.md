# Contributing to `twilio-agent-connect-python`

We'd love for you to contribute to our source code and to make `twilio-agent-connect-python` even better than it is today! Here are the guidelines we'd like you to follow:

- [Code of Conduct](#code-of-conduct)
- [Question or Problem?](#got-an-apiproduct-question-or-problem)
- [Issues and Bugs](#found-an-issue)
- [Feature Requests](#want-a-feature)
- [Documentation Fixes](#want-a-doc-fix)
- [Submission Guidelines](#submission-guidelines)
- [Coding Rules](#coding-rules)
- [Security](#security)

## Code of Conduct

Help us keep this project open and inclusive. Please be kind and considerate of other developers, and treat all community members with respect.

## Got an API/Product Question or Problem?

If you have questions about how to use the SDK, please check out the [README](README.md) and [Getting Started guide](getting_started/README.md) first.

If you still need help, reach out to [Twilio Support](https://www.twilio.com/help/contact). GitHub issues are reserved for bug reports and feature requests, not general support questions.

## Found an Issue?

If you find a bug in the source code or a mistake in the documentation, you can help us by submitting an issue to our [GitHub Repository][github]. Even better, you can submit a Pull Request with a fix.

## Want a Feature?

You can request a new feature by submitting an issue to our [GitHub Repository][github].

If you would like to implement a new feature then consider what kind of change it is:

- **Major Changes** should be discussed first in an issue so that we can coordinate efforts, prevent duplication of work, and help you craft the change so that it is successfully accepted into the project.
- **Small Changes** can be crafted and submitted to the [GitHub Repository][github] as a Pull Request.

## Want a Doc Fix?

If you want to help improve the docs, create an issue or submit a Pull Request with your proposed changes.

## Submission Guidelines

### Submitting an Issue

Before you submit your issue, search the archive — maybe your question was already answered.

If your issue appears to be a bug, and hasn't been reported, open a new issue. Help us maximize the effort we can spend fixing issues and adding new features by not reporting duplicate issues. Providing the following information will increase the chances of your issue being dealt with quickly:

- **Overview of the Issue** - if an error is being thrown, include the stack trace
- **Motivation / Use Case** - explain why this is a bug for you
- **SDK Version** - which version of the SDK are you using?
- **Python Version** - which version of Python are you running? (must be 3.11+)
- **Operating System** - if relevant
- **Reproduce the Error** - provide steps or an isolated code snippet that reproduces the issue
- **Related Issues** - has a similar issue been reported before?
- **Suggest a Fix** - if you can't fix the bug yourself, perhaps you can point to what might be causing the problem

### Submitting a Pull Request

Before you submit your Pull Request (PR) consider the following:

1. Search [GitHub](https://github.com/twilio/twilio-agent-connect-python/pulls) for an open or closed PR that relates to your submission. You don't want to duplicate effort.

2. Fork the repo and create a new branch from `main`:

   ```shell
   git checkout -b my-fix-branch main
   ```

3. Set up your development environment:

   ```shell
   make dev-setup
   ```

4. Make your changes, **including appropriate test cases**.

5. Follow our [Coding Rules](#coding-rules).

6. Run the full validation suite and ensure all checks pass:

   ```shell
   make check
   ```

7. Commit your changes with a descriptive commit message.

8. Push your branch to GitHub:

   ```shell
   git push origin my-fix-branch
   ```

9. Open a Pull Request against `main` and fill out the [PR template](.github/PULL_REQUEST_TEMPLATE.md).

After your pull request is merged, you can safely delete your branch and pull the changes from the main (upstream) repository.

## Coding Rules

To ensure consistency throughout the source code, keep these rules in mind as you are working:

- **Tests** - All features or bug fixes must be tested. Write tests using [pytest](https://docs.pytest.org/).
- **Type Safety** - Code must pass `make type-check` (mypy with the project's configured strictness settings).
- **Linting** - Code must pass `make lint` (ruff).
- **Formatting** - Code must pass `make format` (ruff format — line length 100). Run `make format` to auto-fix.
- **Python Version** - Target Python 3.11+. Use modern syntax (type unions with `|`, etc.).
- **Validation** - Use [Pydantic](https://docs.pydantic.dev/) for runtime validation and type inference.

## Security

### Secure Coding Practice

Contributions follow the [OWASP Secure Coding Practices Quick Reference Guide](https://owasp.org/www-project-secure-coding-practices-quick-reference-guide/), plus these project rules:

- **Validate inbound Twilio requests** - `TACFastAPIServer` checks the `X-Twilio-Signature` of every route it registers (conversation webhook, TwiML, ConversationRelay action, call status/AMD/recording callbacks, Conversation Intelligence webhook) and of the voice WebSocket handshake, against the configured Auth Token. Validation is always on and fails closed: an HTTP request with a missing or invalid signature, or a form body that repeats a parameter name, gets a 403, and a WebSocket handshake is refused with 403 before it is accepted. Protect any new inbound route the same way, with `build_http_signature_dependency` or `build_websocket_signature_dependency` from `tac.server`.
- **Check each tenant's signature with its own token** - In multi-tenant mode (`get_tac=...`), `TACFastAPIServer` accepts only form and JSON bodies, reads the Account SID (the `accountSid` query parameter, else the body), refuses a malformed, repeated or mismatched one, and checks the signature with that tenant's Auth Token, all before a handler runs. `get_tac` is passed `verify(auth_token)`, so a forged request builds no TAC, and an unknown account gets the same 403 as a bad signature.
- **Keep content and credentials out of logs** - Never log message bodies, transcripts, memory queries or results, tool arguments or results, DTMF digits, credentials or `Authorization` headers, or unmasked phone numbers and emails. Log through `tac.get_logger()`, whose loggers (`tac.core.logging`) scrub phone and email patterns from each record before any handler sees it, as a safety net; mask any address you do need with `mask_phone`, `mask_email` or `mask_address`, and TwiML with `redact_twiml_parameters` (`tac.utils.redaction`). Describe a failed API call with `describe_error` (`tac.context.base`), which leaves out request and response content, and log a caught error with `**error_log_fields(e)`, which uses it for API and validation errors and drops their traceback.
- **Credentials come from configuration** - Twilio credentials come only through `TACConfig` or `TACConfig.from_env()`. The Media Streams OpenAI providers take the OpenAI API key from `openai_api_key` in their provider config, or the `OPENAI_API_KEY` environment variable. Never put real credentials in code, examples, tests or fixtures: use obvious placeholders such as `SK123` or `test_token_123`, and keep `.env` files out of commits. Secret scanning with push protection is enabled on this repository.
- **Call fixed hosts** - The API clients start every request at a fixed `https://` Twilio host (`https://<product>.twilio.com`, or `https://<product>.<region>.twilio.com` with a `region` validated as a DNS label), and the Media Streams providers connect to fixed `wss://api.openai.com` endpoints. Usage analytics go to Segment unless `TAC_ANALYTICS_DISABLED=true`. These are fixed starting points, not an enforced allow-list: the API clients follow redirects (`follow_redirects=True`), and httpx drops the `Authorization` header when a redirect leaves the origin. Never build a host from webhook, message or tool input.
- **Validate input at the boundary** - Parse webhook payloads and API responses with the Pydantic models in `tac.models` rather than reading raw dicts. In new code, URL-encode (`urllib.parse.quote(value, safe="")`) or validate an ID before putting it in a URL path.
- **Locked and pinned dependencies** - Dependencies are locked in `uv.lock`, and CI installs with `uv sync --frozen`, so commit the lock file with any dependency change. Dependabot opens weekly update PRs for uv, pip and GitHub Actions, and security updates are applied promptly. GitHub Actions are pinned to full commit SHAs with the version in a comment; pin new ones the same way.
- **Reviewed changes only** - `main` takes changes only through pull requests, with a code owner's approval (new pushes dismiss earlier approvals) and the required `All Checks Passed` status check. Force pushes to and deletion of `main` are blocked.

### Security Tests

These tests run in CI with the rest of `make test`:

- **Signature validation**
  - `tests/test_webhook_validation.py` - `TestValidateTwilioWebhook` (form and JSON bodies; a forged JSON body and a JSON body without `bodySHA256` are rejected), `TestBuildHttpSignatureDependency` (a missing or invalid signature, or a non-UTF-8 body, gets 403), `TestBuildWebsocketSignatureDependency` (a missing or invalid signature is refused with 403), and the URL reconstruction behind proxies the signature is checked against (`TestBuildUrl`, `TestBuildWebsocketUrlAndParams`).
  - `tests/test_multi_tenant_server.py` - `TestInboundCallTwiml` (a bad signature, an unknown account and a query/body mismatch get the same 403; an unparsable host is a 403), the Account SID tests in `TestCallbacksOnMintedUrls` (a repeated, malformed or newline-padded SID is a 400 with no lookup), `test_rejects_a_body_that_is_not_a_form_or_a_json_object_before_the_lookup`, and `TestWithInstanceCache` (a forged request or WebSocket builds no TAC; a forged request for a tenant whose config is invalid gets 403, not 503; a tenant with a missing or non-string auth token gets 403 and builds nothing) and `tests/test_tac_instance_cache.py` (`test_a_forged_request_for_an_invalid_config_builds_nothing_and_does_not_back_off`, `test_a_checked_request_with_no_string_auth_token_is_not_verified`).
  - `tests/test_server.py` - `TestSignatureValidation` (the conversation webhook, TwiML, ConversationRelay action and Conversation Intelligence routes and the voice WebSocket reject unsigned requests) and `TestCallEventRoutes::test_rejects_missing_signature` (call status, AMD and recording callbacks).
- **Log hygiene and redaction**
  - `tests/test_redaction.py` - the mask helpers, `redact_twiml_parameters`, and the formatter safety net (`TestLogOutputRedaction`, `TestFormatterSafetyNet`).
  - `tests/test_tac_logging.py` - records reaching an app's own handler are masked, nested fields and the traceback included (`TestMasksRecordsForAppHandlers`), and so are records logged before a multi-tenant cache builds its first TAC (`test_records_before_the_first_build_are_masked`).
  - `tests/test_multi_tenant_server.py` and `tests/test_tac_instance_cache.py` - the `logs_a_failed_api_call_..._without_its_content` tests (a failed API call in a lookup, build, webhook or voice callback logs no URL query, request or response body, and no traceback) and `test_logs_a_validation_failure_without_the_payload`.
  - `tests/test_log_hygiene.py` - failed API calls, invalid responses and memory retrieval log no request or response content, queries or profile traits, and a failed handoff logs no credentials or request body (`test_failed_handoff_logs_no_credentials_or_request_body`).
  - `tests/test_voice_dtmf.py` - `test_digit_is_never_logged` and `test_digit_is_never_logged_when_handler_raises`.
  - `tests/test_media_streams_shared_provider.py::test_tool_call_logs_no_arguments_or_result` and `tests/test_openai_realtime_provider.py::test_malformed_function_call_logs_no_arguments`.
- **Outbound hosts** - `tests/test_config.py::TestTACConfig::test_config_region_rejects_invalid_values` (a `region` that isn't a DNS label can't change the API host).
- **Inbound sender allow-list** - `test_inbound_to_unconfigured_number_is_dropped` in `tests/test_sms_channel.py`, `tests/test_rcs_channel.py` and `tests/test_whatsapp_channel.py`, and `test_handle_incoming_call_rejects_unconfigured_dialed_number` in `tests/test_voice_channel.py`.
- **Setup wizard** - `tests/test_twilio_setup.py` (binds to `127.0.0.1` unless `TAC_SETUP_HOST` says otherwise) and `tests/test_twilio_setup_url_validation.py` (the wizard sends credentials only to `https://` Twilio Operations URLs, and rejects any other status URL).

New security-relevant behaviour comes with a test listed here.

[github]: https://github.com/twilio/twilio-agent-connect-python
