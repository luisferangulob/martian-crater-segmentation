"""Catalog metrics and geographic comparison of binary instance masks."""

from dataclasses import dataclass, replace
import numpy as np

from .geometry import equivalent_diameter


@dataclass(frozen=True)
class Instance:
    pixels: np.ndarray
    col: int
    row: int
    score: float = 1.0
    clipped: bool = False

    def __post_init__(self):
        pixels = np.asarray(self.pixels, dtype=bool)
        if pixels.ndim != 2 or not pixels.any():
            raise ValueError("An instance must contain foreground in a 2D grid")
        object.__setattr__(self, "pixels", pixels)

    @property
    def area(self):
        return int(self.pixels.sum())

    def center(self):
        rows, cols = np.nonzero(self.pixels)
        return np.array((self.col + cols.mean() + 0.5, self.row + rows.mean() + 0.5))

    def translated(self, col, row):
        return replace(self, col=self.col + col, row=self.row + row)


def overlap(a, b):
    """Return IoU and containment on a common geographic pixel grid."""
    left, top = max(a.col, b.col), max(a.row, b.row)
    right = min(a.col + a.pixels.shape[1], b.col + b.pixels.shape[1])
    bottom = min(a.row + a.pixels.shape[0], b.row + b.pixels.shape[0])
    if left >= right or top >= bottom:
        return 0.0, 0.0
    av = a.pixels[top-a.row:bottom-a.row, left-a.col:right-a.col]
    bv = b.pixels[top-b.row:bottom-b.row, left-b.col:right-b.col]
    common = int(np.count_nonzero(av & bv))
    return common / (a.area + b.area - common), common / min(a.area, b.area)


def deduplicate_october(instances):
    """Prefer complete masks, then confidence, using the October section heuristic."""
    ordered = sorted(instances, key=lambda item: (item.clipped, -item.score, -item.area))
    kept = []
    for candidate in ordered:
        duplicate = False
        for prior in kept:
            scale = equivalent_diameter(max(candidate.area, prior.area))
            if np.linalg.norm(candidate.center() - prior.center()) > 0.35 * scale:
                continue
            iou, containment = overlap(candidate, prior)
            if iou >= 0.5 or (containment >= 0.8 and (candidate.clipped or prior.clipped)):
                duplicate = True
                break
        if not duplicate:
            kept.append(candidate)
    return sorted(kept, key=lambda item: tuple(item.center()[::-1]))


def catalog_match(ious, scores, *, min_iou=0.5, min_score=0.25):
    """Greedily match each catalog column once, in stable confidence order."""
    values = np.asarray(ious, dtype=float)
    scores = np.asarray(scores, dtype=float)
    if values.ndim != 2 or scores.shape != (values.shape[0],):
        raise ValueError("IoUs must be predictions by catalog objects, with one score per row")
    selected = np.argsort(-scores, kind="stable")
    pairs, used, hits = [], set(), []
    for row in selected[scores[selected] >= min_score]:
        options = np.argsort(-values[row], kind="stable")
        match = next((int(col) for col in options if col not in used and values[row, col] >= min_iou), None)
        hits.append(match is not None)
        if match is not None:
            used.add(match)
            pairs.append((int(row), match))
    return pairs, np.asarray(hits, dtype=bool)


def mask_average_precision(ious, scores, *, min_iou=0.5, min_score=0.001):
    """Compute 101-point interpolated AP for one IoU threshold and catalog."""
    values = np.asarray(ious)
    _, hits = catalog_match(values, scores, min_iou=min_iou, min_score=min_score)
    if not len(hits) or not values.shape[1]:
        return 0.0
    true_positives = np.cumsum(hits)
    precision = true_positives / np.arange(1, len(hits) + 1)
    recall = true_positives / values.shape[1]
    return float(np.mean([precision[recall >= r].max(initial=0) for r in np.linspace(0, 1, 101)]))


def diameter_recall(diameters, matched_columns, edges):
    """Report matched unique objects per half-open source-diameter interval."""
    diameters = np.asarray(diameters, dtype=float)
    matched = set(matched_columns)
    for lower, upper in zip(edges, edges[1:]):
        cohort = set(np.flatnonzero((diameters >= lower) & (diameters < upper)))
        count = len(cohort & matched)
        yield lower, upper, len(cohort), count, count / len(cohort) if cohort else None


def shifted_overlap(first, second, *, first_origin, second_origin):
    """Compare local agreement and overlap after applying both window origins."""
    return {
        "window_iou": overlap(first, second)[0],
        "geographic_iou": overlap(first.translated(*first_origin), second.translated(*second_origin))[0],
    }


def repeatability_pairs(first, second, *, origins=((0, 0), (0, 0)), min_iou=0.5):
    """Compare layouts with greedy one-to-one IoU pairing in each coordinate frame.

    The caller supplies matched windows for relative comparisons and restricts
    both input lists to common image support for geographic interpretation.
    Changing confidence or clipping can alter repeatability.
    """
    worlds = ([p.translated(*origins[0]) for p in first],
              [p.translated(*origins[1]) for p in second])
    result = {}
    for label, a, b in (("window", first, second), ("geographic", *worlds)):
        scored = [(overlap(p, q)[0], i, j) for i, p in enumerate(a) for j, q in enumerate(b)]
        pairs, used_first, used_second = [], set(), set()
        for iou, i, j in sorted(scored, key=lambda item: -item[0]):
            if iou < min_iou:
                break
            if i in used_first or j in used_second:
                continue
            used_first.add(i)
            used_second.add(j)
            pairs.append(dict(first=i, second=j, iou=iou,
                              displacement_px=(worlds[1][j].center() - worlds[0][i].center()).tolist()))
        result[label] = pairs
    return result
