"""Exchange failures that the execution loop can handle without repeating an entry."""


import logging
from contextlib import contextmanager
from time import monotonic


@contextmanager
def request_context(venue, method, path):
    request = f"{venue} {method} {path}"
    started = monotonic()
    try:
        yield
    except Exception as exc:
        exc.exchange_request = f"{request} ({monotonic() - started:.1f}s)"
        raise
    else:
        duration = monotonic() - started
        if duration >= 10:
            logging.getLogger("Krypton").warning("Consulta demorada. %s levou %.1fs.", request, duration)


class ExchangeError(RuntimeError):
    def __init__(self, message, status, code, *, rejected=False, crossed=False):
        super().__init__(message)
        self.status = status
        self.code = code
        self.rejected = rejected
        self.crossed = crossed
