"""Offline statistics for saved catalog IoUs, mask measurements and run histories."""

import numpy as np

from .evaluation import catalog_match, diameter_recall, mask_average_precision


def score_table(ious, scores, *, minimum_score=0.001, operating_score=0.25):
    """Return catalog-reference PR points and size-independent mask summaries.

    Input rows are saved predictions and columns are unique reference objects.
    The curve is limited to the score range represented in the input archive.
    """
    ious = np.asarray(ious, dtype=float)
    scores = np.asarray(scores, dtype=float)
    if ious.ndim != 2 or ious.shape[1] == 0 or scores.shape != (ious.shape[0],):
        raise ValueError("Expected predictions by nonempty catalog, with one score per prediction")
    if any(not np.isfinite(x).all() or np.any((x < 0) | (x > 1)) for x in (ious, scores)):
        raise ValueError("IoUs and scores must be finite fractions")
    if not 0 <= minimum_score <= operating_score <= 1:
        raise ValueError("Require 0 <= minimum score <= operating score <= 1")
    assignments, hits = catalog_match(ious, scores, min_iou=.5, min_score=minimum_score)
    ranked = np.argsort(-scores, kind="stable")
    ranked = ranked[scores[ranked] >= minimum_score]
    matched_by_row = dict(assignments)
    curve, predictions = [], []
    cumulative = np.cumsum(hits)
    for i, row in enumerate(ranked):
        ref = matched_by_row.get(int(row))
        predictions.append(dict(prediction_row=int(row), confidence=float(scores[row]),
                                catalog_column=ref, assigned_iou=float(ious[row, ref]) if ref is not None else None))
        if i + 1 == len(ranked) or scores[row] != scores[ranked[i + 1]]:
            curve.append(dict(confidence=float(scores[row]), retained=i+1, matched=int(cumulative[i]),
                              precision=float(cumulative[i]/(i+1)), recall=float(cumulative[i]/ious.shape[1])))
    aps = [mask_average_precision(ious, scores, min_iou=float(t), min_score=minimum_score)
           for t in np.linspace(.50, .95, 10)]
    operating_matches, operating_hits = catalog_match(ious, scores, min_score=operating_score)
    return dict(catalog_objects=ious.shape[1], minimum_score=minimum_score, mask_iou=.5,
                operating_score=operating_score, ap50=aps[0], map50_95=float(np.mean(aps)),
                precision=len(operating_matches)/len(operating_hits) if len(operating_hits) else None,
                recall=len(operating_matches)/ious.shape[1], curve=curve, predictions=predictions,
                operating_columns=[col for _, col in operating_matches])


def size_summary(catalog_sizes, operating_columns, edges):
    """Count catalog-matched references in explicit half-open diameter intervals."""
    return [dict(lower=lo, upper=hi, references=n, matched=m, recall=recall)
            for lo, hi, n, m, recall in diameter_recall(catalog_sizes, operating_columns, edges)]


def residual_rows(reference, observed):
    """Return signed and absolute errors and reference-normalized fractions."""
    if len(reference) != len(observed):
        raise ValueError("Reference and observed diameters must be paired")
    rows = []
    for ref, pred in zip(reference, observed):
        if not np.isfinite([ref, pred]).all() or ref <= 0 or pred < 0:
            raise ValueError("Expected finite diameters and strictly positive references")
        rows.append(dict(reference=float(ref), observed=float(pred), signed=float(pred-ref),
                         absolute=float(abs(pred-ref)), relative=float((pred-ref)/ref)))
    return rows


def overlap_ecdf(values):
    """Return the empirical distribution of recorded overlaps, including zero."""
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or not np.isfinite(values).all() or np.any((values < 0) | (values > 1)):
        raise ValueError("ECDF inputs must be finite overlap fractions")
    support, counts = np.unique(values, return_counts=True)
    return [dict(iou=float(x), cumulative_fraction=float(k/len(values)), n=len(values))
            for x, k in zip(support, np.cumsum(counts))]
