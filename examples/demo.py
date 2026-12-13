"""Run the two-pass gate on synthetic unit directions."""

import json
import sys
from dataclasses import asdict

from speaker_segment_gate import screen_segments

LABELS = ["Reference-like", "Mixed window", "Consistent", "Different speaker", "Borderline"]


def example():
    return screen_segments(
        [[1, 0], [1, 0.12], [1, -0.08]],
        [[1, 0.2], [1, 0.16], [1, 0.35], [0.12, 1], [0.72, 0.70]],
        [
            [[1, 0.25], [1, 0.19]],
            [[1, 0.08], [0.08, -1], [1, 0.15]],
            [[1, 0.28], [1, 0.45]],
            [[0.18, 1], [0.04, 1]],
            [[0.74, 0.68], [0.55, 0.84]],
        ],
        min_whole=0.72, min_window=0.5, adapt_fraction=0.45,
        durations=[2.0, 4.3, 2.7, 2.6, 2.1],
    )


if __name__ == "__main__":
    result = example()
    if "--json" in sys.argv:
        print(json.dumps({"labels": LABELS, **asdict(result)}))
    else:
        for label, outcome in zip(LABELS, result.final):
            print(f"{label:18s} whole={outcome.whole:+.3f} weakest={outcome.weakest:+.3f} {outcome.accepted}")
