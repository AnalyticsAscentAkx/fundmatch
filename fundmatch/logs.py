"""Structured logs: one JSON line per step, with the request it belongs to."""
import json
import logging
import time
import traceback
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

logger = logging.getLogger("fundmatch")
_request_id: ContextVar[str] = ContextVar("request_id", default="-")


def setup_logging() -> None:
    """Print FundMatch's own log lines as they are. Safe to call more than once."""
    if not logger.handlers:
        logger.addHandler(logging.StreamHandler())
    logger.setLevel(logging.INFO)
    logger.propagate = False


def new_request_id() -> str:
    """Create an id for this request; every step logged from here on carries it."""
    request_id = uuid.uuid4().hex[:12]
    _request_id.set(request_id)
    return request_id


def log_failure() -> None:
    """Log the error being handled, with its traceback, as one JSON line."""
    logger.error(json.dumps({"request_id": _request_id.get(), "status": "failed",
                             "traceback": traceback.format_exc()}))


@contextmanager
def log_step(step: str) -> Iterator[None]:
    """Log the step's name, duration and whether it worked. Never log the researcher's text."""
    start, status = time.perf_counter(), "ok"
    try:
        yield
    except BaseException as e:
        status = type(e).__name__
        raise
    finally:
        logger.info(json.dumps({"request_id": _request_id.get(), "step": step, "status": status,
                                "duration_ms": round((time.perf_counter() - start) * 1000)}))
