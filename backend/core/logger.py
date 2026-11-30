from __future__ import annotations

from collections import defaultdict, deque
import logging
import sys
import time
from typing import Any

import numpy as np
import orjson

try:
    import structlog
except ImportError:  # pragma: no cover - fallback when structlog not installed locally
    structlog = None  # type: ignore[assignment]


class _FallbackLogger:
    """Minimal JSON logger compatible with structlog's kwargs signature."""

    def __init__(self, logger: logging.Logger) -> None:
        self._logger = logger

    def _emit(self, level: int, event: str, **kwargs: Any) -> None:
        if not self._logger.isEnabledFor(level):
            return
        payload = {"event": event, "ts_ns": time.time_ns(), **kwargs}
        self._logger.log(level, orjson.dumps(payload, default=str).decode("utf-8"))

    def debug(self, event: str, **kwargs: Any) -> None:
        self._emit(logging.DEBUG, event, **kwargs)

    def info(self, event: str, **kwargs: Any) -> None:
        self._emit(logging.INFO, event, **kwargs)

    def warning(self, event: str, **kwargs: Any) -> None:
        self._emit(logging.WARNING, event, **kwargs)

    def error(self, event: str, **kwargs: Any) -> None:
        self._emit(logging.ERROR, event, **kwargs)

    def critical(self, event: str, **kwargs: Any) -> None:
        self._emit(logging.CRITICAL, event, **kwargs)

    def bind(self, **kwargs: Any) -> "_FallbackLogger":
        return self


def configure_logging(level: str = "INFO") -> None:
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    logging.basicConfig(
        format="%(message)s",
        stream=sys.stdout,
        level=numeric_level,
        force=True,
    )

    if structlog is not None:
        structlog.configure(
            processors=[
                structlog.contextvars.merge_contextvars,
                structlog.processors.add_log_level,
                structlog.processors.TimeStamper(fmt="iso", utc=False),
                structlog.processors.StackInfoRenderer(),
                structlog.processors.format_exc_info,
                structlog.processors.JSONRenderer(
                    serializer=lambda obj, **kw: orjson.dumps(obj, default=str).decode("utf-8")
                ),
            ],
            wrapper_class=structlog.make_filtering_bound_logger(numeric_level),
            context_class=dict,
            logger_factory=structlog.PrintLoggerFactory(),
            cache_logger_on_first_use=True,
        )


def get_logger(name: str) -> Any:
    if structlog is not None:
        return structlog.get_logger(name)
    return _FallbackLogger(logging.getLogger(name))


class MicrosecondProfiler:
    """Zero-allocation-friendly rolling latency tracker for hot-path stages."""

    def __init__(self, window_size: int = 2048) -> None:
        self._window_size = window_size
        self._samples: dict[str, deque[float]] = defaultdict(
            lambda: deque(maxlen=self._window_size)
        )

    def record(self, stage: str, duration_us: float) -> None:
        self._samples[stage].append(duration_us)

    def start(self) -> int:
        return time.perf_counter_ns()

    def stop(self, stage: str, start_ns: int) -> float:
        duration_us = (time.perf_counter_ns() - start_ns) / 1_000.0
        self._samples[stage].append(duration_us)
        return duration_us

    def summary(self) -> dict[str, dict[str, float]]:
        out: dict[str, dict[str, float]] = {}
        for stage, buf in self._samples.items():
            if not buf:
                continue
            arr = np.fromiter(buf, dtype=np.float64, count=len(buf))
            out[stage] = {
                "count": float(arr.size),
                "p50_us": float(np.percentile(arr, 50)),
                "p95_us": float(np.percentile(arr, 95)),
                "p99_us": float(np.percentile(arr, 99)),
                "max_us": float(np.max(arr)),
                "mean_us": float(np.mean(arr)),
            }
        return out
