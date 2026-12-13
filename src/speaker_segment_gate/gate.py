from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from math import ceil, isfinite

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class SegmentScores:
    """Scores and acceptance for one screening pass."""

    whole: float
    weakest: float
    weakest_index: int
    accepted: bool


@dataclass(frozen=True)
class GateResult:
    initial: tuple[SegmentScores, ...]
    final: tuple[SegmentScores, ...]
    support_indices: tuple[int, ...]
    reference: tuple[float, ...]
    adapted_reference: tuple[float, ...]


def _matrix(values: ArrayLike, name: str, *, allow_empty: bool = False) -> FloatArray:
    array = np.asarray(values)
    if np.iscomplexobj(array):
        raise ValueError(f"{name} must be real")
    vectors = np.asarray(array, dtype=np.float64)
    if vectors.ndim != 2 or not vectors.shape[1] or (not len(vectors) and not allow_empty):
        raise ValueError(f"{name} must be a nonempty embedding matrix with consistent columns")
    if not np.isfinite(vectors).all():
        raise ValueError(f"{name} must be finite")
    magnitudes = np.max(np.abs(vectors), axis=1, keepdims=True)
    if (magnitudes == 0).any():
        raise ValueError(f"{name} contains a zero vector")
    scaled = vectors / magnitudes
    return scaled / np.linalg.norm(scaled, axis=1, keepdims=True)


def _score(
    anchor: FloatArray,
    segments: FloatArray,
    windows: list[FloatArray],
    whole_floor: float,
    window_floor: float,
) -> tuple[SegmentScores, ...]:
    whole = np.clip(segments @ anchor, -1, 1)
    scores = []
    for segment, parts in zip(whole, windows):
        values = np.clip(parts @ anchor, -1, 1)
        worst = int(np.argmin(values))
        low = float(values[worst])
        accepted = bool(segment >= whole_floor and low >= window_floor)
        scores.append(SegmentScores(float(segment), low, worst, accepted))
    return tuple(scores)


def screen_segments(
    reference_embeddings: ArrayLike,
    segment_embeddings: ArrayLike,
    window_embeddings: Iterable[ArrayLike],
    *,
    min_whole: float = 0.55,
    min_window: float = 0.30,
    adapt_fraction: float = 0,
    anchor_weight: float = 0.5,
    durations: ArrayLike | None = None,
) -> GateResult:
    """Screen whole embeddings and their weakest windows against a reference.

    When enabled, adaptation uses a fraction of the initial passing segments,
    ordered by whole-segment score. Each support weight is its duration.
    """
    if not all(isfinite(x) and -1 <= x <= 1 for x in (min_whole, min_window)):
        raise ValueError("score thresholds must be in [-1, 1]")
    if not 0 <= adapt_fraction <= 1 or not 0.5 <= anchor_weight <= 1:
        raise ValueError("adapt_fraction must be in [0, 1] and anchor_weight in [0.5, 1]")

    refs = _matrix(reference_embeddings, "reference_embeddings")
    segments = _matrix(segment_embeddings, "segment_embeddings", allow_empty=True)
    windows = [_matrix(parts, "window_embeddings") for parts in window_embeddings]
    if len(windows) != len(segments):
        raise ValueError("provide one window matrix per segment")
    if segments.shape[1] != refs.shape[1] or any(parts.shape[1] != refs.shape[1] for parts in windows):
        raise ValueError("embedding dimensions differ")
    weights = np.ones(len(segments), dtype=np.float64)
    if durations is not None:
        raw = np.asarray(durations)
        if np.iscomplexobj(raw):
            raise ValueError("durations must be real")
        weights = np.asarray(raw, dtype=np.float64)
        if weights.shape != (len(segments),) or not np.isfinite(weights).all() or (weights <= 0).any():
            raise ValueError("provide one positive finite duration per segment")

    centroid = refs.mean(axis=0)
    magnitude = np.linalg.norm(centroid)
    if magnitude < 1e-12:
        raise ValueError("reference embeddings cancel out")
    anchor = centroid / magnitude
    initial = _score(anchor, segments, windows, min_whole, min_window)
    passing = [i for i, score in enumerate(initial) if score.accepted]
    passing.sort(key=lambda i: -initial[i].whole)
    support = tuple(passing[:ceil(adapt_fraction * len(passing))]) if anchor_weight < 1 else ()
    updated = anchor
    if support:
        selected = list(support)
        mass = weights[selected]
        mass = mass / mass.max()
        candidate = (mass / mass.sum()) @ segments[selected]
        norm = np.linalg.norm(candidate)
        if norm >= 1e-12:
            merged = anchor_weight * anchor + (1 - anchor_weight) * candidate / norm
            norm = np.linalg.norm(merged)
            if norm >= 1e-12:
                updated = merged / norm
    final = initial if updated is anchor else _score(updated, segments, windows, min_whole, min_window)
    return GateResult(initial, final, support, tuple(map(float, anchor)), tuple(map(float, updated)))
