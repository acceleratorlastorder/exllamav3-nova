#!/usr/bin/env python3
"""Opt-in, per-request control of serial MTP depth for the regular Nova SM86 build."""
from copy import deepcopy
import os
from pathlib import Path


def marker():
    root = os.environ.get("XDG_CONFIG_HOME")
    config = Path(root) if root and os.path.isabs(root) else Path.home() / ".config"
    return config / "nova" / "adaptive-draft.enabled"


def enabled():
    try:
        flag = marker()
        return flag.is_file() and not flag.is_symlink()
    except OSError:
        return False


def for_job(generator, job):
    # The 4/15 single-sequence Nova overlay reserves 15 slots for the verifier.
    # Do not change other profiles, image jobs or drafters with different buffers.
    if (not generator._nova_copy or generator.draft_calibrator is None
            or generator.draft_model.caps.get("block_draft") or generator.draft_recurrent
            or len(job.sequences) != 1 or job.embeddings or not enabled()):
        return None
    return AdaptiveDraft(generator.draft_calibrator)


class AdaptiveDraft:
    """Learn from verified serial proposals only. A copy uses just one MTP call."""

    CAPS = (1, 2, 3, 4, 6, 8, 10, 12)
    BLOCK = 8

    def __init__(self, calibrator):
        # Warm start from the regular confidence bins without training them on the experiment.
        self.calibrator = deepcopy(calibrator)
        self.cap = 4
        self.previous_cost = None
        self.cooldown = 0
        self.widths = [0] * (self.CAPS[-1] + 1)
        self.copies = 0
        self._reset()

    def _reset(self):
        self.rounds = self.proposed = self.accepted = self.full = 0
        self.seconds = 0.0

    def observe(self, width, accepted, seconds):
        if width == 15:
            self.copies += 1
            return
        self.widths[width] += 1
        self.rounds += 1
        self.proposed += width
        self.accepted += accepted
        self.full += accepted == self.cap
        self.seconds += seconds
        if self.rounds < self.BLOCK:
            return

        # A verifier pass emits the accepted prefix plus one target token.
        # Test larger caps only when the current cap is actually being reached.
        # Back off if the probe was slower, even with a high acceptance ratio.
        cost = self.seconds / (self.rounds + self.accepted)
        rate = self.accepted / self.proposed
        index = self.CAPS.index(self.cap)
        slow = self.previous_cost is not None and cost > self.previous_cost * 1.10
        self.previous_cost = None
        self.cooldown = max(0, self.cooldown - 1)
        if slow or rate < 0.38 or (self.cap > 3 and rate < 0.55):
            self.cap = self.CAPS[max(0, index - 1)]
            self.cooldown = 3 if slow else 1
        elif (not self.cooldown and self.full >= 2 and index < len(self.CAPS) - 1
              and rate >= (0.50 if self.cap < 3 else 0.68)):
            self.previous_cost = cost
            self.cap = self.CAPS[index + 1]
        self._reset()

    def report(self):
        counts = " ".join(f"{n}:{count}" for n, count in enumerate(self.widths) if count)
        print(f"Nova adaptive | serial widths {counts} | copies {self.copies}", flush=True)


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Experimental Nova MTP depth for newly queued text requests")
    parser.add_argument("action", choices=["status", "on", "off"], nargs="?", default="status")
    action = parser.parse_args().action
    flag = marker()
    if action == "on":
        flag.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
        if not enabled():
            with flag.open("xb"):
                pass
    elif action == "off":
        flag.unlink(missing_ok=True)
    print("Nova adaptive drafting is " + ("on" if enabled() else "off") + " for new text requests.")


if __name__ == "__main__":
    main()
