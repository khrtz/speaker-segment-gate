# Speaker Segment Gate

[日本語](README.md) · [CI](https://github.com/khrtz/speaker-segment-gate/actions/workflows/ci.yml) · [Releases](https://github.com/khrtz/speaker-segment-gate/releases)

![The whole clip matches its reference, but a low-scoring subwindow vetoes a mixed clip.](docs/overview.png)

Screen whole speech clips and their subwindows against a reference speaker embedding. A strong whole-clip match can still be vetoed when part of the clip scores below its window threshold.

## Install

Python 3.10 or newer. NumPy is the only runtime dependency.

```sh
python -m pip install https://github.com/khrtz/speaker-segment-gate/releases/download/v0.1.0/speaker_segment_gate-0.1.0-py3-none-any.whl
```

## Quickstart

```python
from speaker_segment_gate import screen_segments

result = screen_segments(
    reference_embeddings=[[1, 0], [1, 0.1]],
    segment_embeddings=[[1, 0], [1, 0.1]],
    window_embeddings=[[[1, 0], [1, 0.2]], [[1, 0], [0, -1]]],
    min_whole=0.6,
    min_window=0.4,
)

print([part.accepted for part in result.final])  # [True, False]
```

- Provide finite embeddings from one encoder. The caller supplies speech boundaries, windows, and the encoder outputs. The package runs model-independent scoring.
- `initial` and `final` report the whole score, weakest-window score and index, and decision. Both thresholds are inclusive.
- Optional adaptation selects the highest scoring fraction of first-pass accepts and can weight them by duration. The original reference retains at least half of the mixture coefficient. Thresholds should be tuned on labeled examples from the intended domain.

## Demo and tests

The figure uses outputs from the demo on synthetic inputs. [Demo source](examples/demo.py)

```sh
python -m pip install -e ".[test]"
python -m pytest
python examples/demo.py
```

[MIT License](LICENSE)
