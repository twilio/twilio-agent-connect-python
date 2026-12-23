"""Errors raised by channels."""


class UnconfiguredAgentAddressError(RuntimeError):
    """An inbound call or message was addressed to an agent address that is not configured.

    Reported through ``TAC.on_error``. It subclasses ``RuntimeError`` so handlers written
    for the plain ``RuntimeError`` this replaced keep working.
    """
