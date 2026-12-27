"""Opt-in prefill scheduling for CPU-split NemoChonk on a single SM86 GPU."""


def stream_threshold(rows: int, default: int) -> int:
    """Cap the measured crossover only in the ranges covered by the short-prompt sweep."""
    if rows < 32 or rows > 4096:
        return default
    cap = 4 if rows <= 64 else 6 if rows <= 128 else 8
    return min(default, cap)
