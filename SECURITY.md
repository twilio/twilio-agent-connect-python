# Security Policy

Thank you for helping keep twilio-agent-connect-python
and the people who use it safe.

## Reporting a vulnerability

**Please do not report security vulnerabilities through public GitHub issues,
pull requests or discussions.**

Report them through Twilio's Vulnerability Disclosure Program:

https://www.twilio.com/en-us/security/vulnerability-disclosure-program

Reports there reach Twilio's Product Security team, who triage them.

Please include as much of the following as you can:

- The type of issue and the package, file or version affected.
- Steps to reproduce it, and a proof of concept if you have one.
- Its impact: what an attacker could do with it.

## Coordinated disclosure

Please give us reasonable time to investigate and fix an issue before you
disclose it publicly, test only against your own Twilio account and
resources, and avoid privacy violations, data destruction and service
disruption.

## Scope

- **In scope:** the SDK code in this repository, for example webhook and
  WebSocket signature validation in the built-in server, handling of
  credentials, what the SDK logs, and the example and setup code under
  `getting_started/`.
- **Your deployment:** this project is a library that runs in your own
  application and infrastructure. TLS termination, network exposure, secret
  storage and log handling there are yours to configure.
- **Twilio products and services:** report vulnerabilities in Twilio's own
  APIs or infrastructure through the same program.

## Supported versions

Security fixes go into the latest release. Please upgrade to it before
reporting.
