"""Concurrent execution helpers for evaluation runs."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import AbstractContextManager
import threading
from typing import Callable, TypeVar

_T = TypeVar("_T")


def run_models_parallel(
    models: list[str],
    operation: Callable[[str], _T],
    max_concurrent_models: int = 3,
) -> list[tuple[str, _T]]:
    if max_concurrent_models <= 0:
        raise ValueError("max_concurrent_models must be positive")
    if not models:
        return []
    with ThreadPoolExecutor(max_workers=min(len(models), max_concurrent_models)) as executor:
        futures = {executor.submit(operation, model): model for model in models}
        results: dict[str, _T] = {}
        for future in as_completed(futures):
            results[futures[future]] = future.result()
    return [(model, results[model]) for model in models]


class AdaptiveConcurrencyGate(AbstractContextManager["AdaptiveConcurrencyGate"]):
    """Limit concurrent uncached calls and reduce the limit after throttling."""

    def __init__(self, initial_limit: int, minimum_limit: int = 1) -> None:
        if initial_limit <= 0:
            raise ValueError("initial_limit must be positive")
        if minimum_limit <= 0:
            raise ValueError("minimum_limit must be positive")
        self.initial_limit = initial_limit
        self.limit = initial_limit
        self.minimum_limit = minimum_limit
        self.active = 0
        self.throttle_events = 0
        self._condition = threading.Condition()

    def __enter__(self) -> "AdaptiveConcurrencyGate":
        with self._condition:
            while self.active >= self.limit:
                self._condition.wait()
            self.active += 1
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        with self._condition:
            self.active -= 1
            self._condition.notify_all()

    def throttle(self) -> int:
        with self._condition:
            previous = self.limit
            self.limit = max(self.minimum_limit, self.limit // 2)
            if self.limit != previous:
                self.throttle_events += 1
                print(
                    f"Adaptive concurrency reduced: {previous} -> {self.limit}"
                    f" (active={self.active})",
                    flush=True,
                )
        return self.limit
