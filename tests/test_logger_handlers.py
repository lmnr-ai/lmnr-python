"""get_default_logger must attach at most one handler per logger.

`logging.getLogger(name)` returns the same logger object every call, so an unguarded
`addHandler` stacks a handler per call and emits every message once per handler. Callers
legitimately call it repeatedly — notably `LaminarSpan.__init__`, so the duplicate count grew
with the number of spans a run created.
"""

import logging
from unittest.mock import MagicMock

from lmnr import Laminar
from lmnr.sdk.log import get_default_logger


def _handler_count(name: str) -> int:
    # pytest >= 9.2 attaches its own capture handlers to every non-propagating
    # logger while a test runs; only count ours.
    return sum(
        1 for h in logging.getLogger(name).handlers if not type(h).__module__.startswith("_pytest")
    )


def test_repeated_calls_attach_only_one_handler():
    name = "lmnr.test.repeated"
    logging.getLogger(name).handlers.clear()

    for _ in range(25):
        _logger = get_default_logger(name)

    assert _handler_count(name) == 1


def test_a_message_is_emitted_once(caplog: MagicMock):
    name = "lmnr.test.emit_once"
    logging.getLogger(name).handlers.clear()

    logger = get_default_logger(name)
    for _ in range(5):
        _logger = get_default_logger(name)

    # propagate=False by default, so caplog needs the records routed to it.
    with caplog.at_level(logging.WARNING, logger=name):
        logging.getLogger(name).propagate = True
        logger.warning("only once")

    assert [r.message for r in caplog.records].count("only once") == 1


def test_our_loggers_do_not_propagate():
    """We attach our own handler, so propagating would double-emit through any root
    handler the host app installed (e.g. after logging.basicConfig()). An earlier fix
    passed propagate=True to satisfy a caplog-based test and reintroduced exactly the
    duplication this module exists to prevent."""
    Laminar._initialize_logger()
    _logger = get_default_logger("lmnr.opentelemetry_lib.tracing")
    _logger = get_default_logger("lmnr.opentelemetry_lib.tracing")

    for name in ("lmnr.sdk.laminar", "lmnr.opentelemetry_lib.tracing"):
        logger = logging.getLogger(name)
        assert logger.propagate is False, f"{name} must not propagate"
        assert _handler_count(name) == 1, f"{name} must have exactly one handler"


def test_a_foreign_handler_is_left_alone():
    """We only dedupe OUR handler, so a user's own handler must survive."""
    name = "lmnr.test.foreign"
    logger = logging.getLogger(name)
    logger.handlers.clear()
    foreign = logging.StreamHandler()
    logger.addHandler(foreign)

    _logger = get_default_logger(name)
    _logger = get_default_logger(name)

    assert foreign in logger.handlers
    # The user's handler plus exactly one of ours.
    assert _handler_count(name) == 2
