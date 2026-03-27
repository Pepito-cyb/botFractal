"""
Thread-safe ring buffer for price data.

Stores the last N close prices and provides a numpy array view
for fractal calculations.
"""

import threading

import numpy as np


class PriceBuffer:
    """Fixed-size circular buffer for close prices."""

    def __init__(self, capacity: int = 1024):
        self.capacity = capacity
        self._buffer = np.zeros(capacity, dtype=np.float64)
        self._count = 0
        self._head = 0
        self._lock = threading.Lock()

    def push(self, price: float) -> None:
        """Add a new price to the buffer."""
        with self._lock:
            self._buffer[self._head] = price
            self._head = (self._head + 1) % self.capacity
            if self._count < self.capacity:
                self._count += 1

    def push_many(self, prices: np.ndarray) -> None:
        """Add multiple prices to the buffer."""
        for p in prices:
            self.push(float(p))

    def as_array(self) -> np.ndarray:
        """Return prices as a chronologically-ordered numpy array."""
        with self._lock:
            if self._count == 0:
                return np.array([], dtype=np.float64)
            if self._count < self.capacity:
                return self._buffer[: self._count].copy()
            # Buffer is full — unwrap from head position
            return np.concatenate([
                self._buffer[self._head :],
                self._buffer[: self._head],
            ]).copy()

    @property
    def is_full(self) -> bool:
        return self._count >= self.capacity

    def __len__(self) -> int:
        return self._count

    def clear(self) -> None:
        with self._lock:
            self._buffer[:] = 0.0
            self._count = 0
            self._head = 0
