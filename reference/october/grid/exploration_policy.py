"""Separate, bound exploratory approval. Never certifies complete ground truth.

The strict review module is unchanged. Templates are unsigned; this software
validates workflow records, not a person's identity or annotation correctness.
"""
import hashlib
import json
import csv
from pathlib import Path
from review_preflight import binding, digest, preflight_annotations, signed

CONTRACT = 'exploration_approval_bound_v1'
LIMITATIONS = (
    'catalog_may_omit_craters', 'empty_labels_are_not_verified_negatives',
    'catalog_metrics_are_not_unbiased_inventory_metrics',
    'exposed_test_pilot_is_not_an_untouched_holdout',
    'numerical_crs_consistency_is_not_independent_scientific_certification',
)
DECISIONS = ('low_area_policy', 'large_fragment_policy', 'spatial_independence', 'crs_alignment')


def plan_context(metadata, grid):
    return dict(config={k: v for k, v in metadata['config'].items()
                       if k not in ('base_dir', 'output_dir', 'review_complete')},
                objects=metadata['objects'], provenance=metadata['provenance'],
                footprints=[{k: t[k] for k in ('id', 'row', 'col', 'bounds')} for t in grid])


def record_policy_fingerprint(record, mask_bytes, label_bytes):
    return dict(tile_id=record['tile_id'], split=record['split'],
                label_ids=record['label_ids'], full_view_ids=record['full_view_ids'],
                partial_tile_ids=record['partial_tile_ids'], ignored_objects=record['ignored_objects'],
                usable_loss_pixels=record['usable_loss_pixels'],
                mask_pixels_sha256=hashlib.sha256(mask_bytes).hexdigest(),
                label_text_sha256=hashlib.sha256(label_bytes).hexdigest())


def write_exploration_template(root, preflight_report):
    """For a FUTURE complete export only. No approvals or review rows are changed."""
    root = Path(root)
    meta = json.loads((root / 'project.json').read_text())
    records = [json.loads(s) for s in (root / 'records.jsonl').read_text().splitlines() if s.strip()]
    current = binding(root, meta, records)
    report = Path(preflight_report)
    value = dict(contract=CONTRACT, status='pending', reviewer='', reviewed_at_utc='',
                 dataset_sha256=current['dataset_sha256'],
                 source_snapshot_sha256=current['source_snapshot_sha256'],
                 preflight_report_sha256=hashlib.sha256(report.read_bytes()).hexdigest(),
                 mode='supplied_catalog_as_provided',
                 allowed_actions=['exploratory_training', 'catalog_reference_validation'],
                 annotation_completeness_certified=False, zero_label_negatives_verified=False,
                 acknowledged_limitations=[],
                 decisions={k: dict(status='pending', decision='', value='') for k in DECISIONS},
                 note='Approval accepts exploratory use and documented limitations; it does not approve final scientific test metrics.')
    target = root / 'exploration_approval.json'
    if target.exists():
        raise FileExistsError('Existing exploratory approval will not be overwritten.')
    target.write_text(json.dumps(value, indent=2))
    return target


def preflight_training(root, metadata=None, mode='strict', approval_path=None, purpose='train'):
    root = Path(root)
    meta = metadata if metadata is not None else json.loads((root / 'project.json').read_text())
    if mode == 'strict':
        result = preflight_annotations(root, meta)
        return dict(**result, supervision_mode='strict', include_low_area=False)
    if mode != 'as-provided':
        raise ValueError('Unknown supervision mode; choose strict or as-provided explicitly.')
    if purpose not in ('train', 'val'):
        raise ValueError('Exploratory approval does not authorize held-out test scoring or final metrics.')
    if (meta.get('dataset_schema_version') != 2 or meta.get('full_grid_export') is not True
            or meta.get('provenance', {}).get('artifact_validation_only')):
        raise ValueError('Exploratory training requires a complete source-backed schema-2 export; a pilot/replay cannot train.')
    if meta['config'].get('annotation_policy') != 'supplied_catalog_as_provided':
        raise ValueError('Dataset must explicitly declare the supplied-catalog policy.')
    if meta['config'].get('review_complete') is not False:
        raise ValueError('Keep REVIEW_COMPLETE=False for uncertified as-provided annotations.')
    records = [json.loads(s) for s in (root / 'records.jsonl').read_text().splitlines() if s.strip()]
    current = binding(root, meta, records)
    if current != meta.get('annotation_review_contract'):
        raise ValueError('Exploratory dataset binding is stale; artifacts/source metadata changed.')
    # Unknown completeness is accepted only through the separate exploration
    # protocol. Known required corrections are still blocking work items.
    catalog = json.loads((root / 'catalog_review.json').read_text())
    issues = catalog.get('unresolved_mandatory_issues')
    if issues is not None and (type(issues) is not int or issues != 0):
        raise ValueError('Known mandatory catalog corrections remain unresolved.')
    with (root / 'annotation_review.csv').open(newline='') as handle:
        reviews = list(csv.DictReader(handle))
    if any(r.get('review_status') in ('needs_correction', 'mandatory_unresolved') for r in reviews):
        raise ValueError('Known mandatory tile annotation corrections remain unresolved.')
    if approval_path is None:
        raise ValueError('Explicit bound exploration approval is required; no Boolean bypass exists.')
    approval = json.loads(Path(approval_path).read_text())
    for key, expected in (('contract', CONTRACT), ('status', 'approved_for_exploration'),
                          ('mode', 'supplied_catalog_as_provided'),
                          ('dataset_sha256', current['dataset_sha256']),
                          ('source_snapshot_sha256', current['source_snapshot_sha256'])):
        if approval.get(key) != expected:
            raise ValueError('Missing, pending or stale exploratory approval: ' + key)
    signed(approval)
    if (approval.get('annotation_completeness_certified') is not False
            or approval.get('zero_label_negatives_verified') is not False):
        raise ValueError('Exploratory approval must not certify complete annotations or verified negatives.')
    if set(approval.get('acknowledged_limitations', [])) != set(LIMITATIONS):
        raise ValueError('Explicit acknowledgment of every exploratory limitation is required.')
    if set(approval.get('allowed_actions', [])) != {'exploratory_training', 'catalog_reference_validation'}:
        raise ValueError('Exploratory action scope must exclude final/test evaluation.')
    report_path = root / 'full_grid_preflight.json'
    report = json.loads(report_path.read_text())
    if hashlib.sha256(report_path.read_bytes()).hexdigest() != approval.get('preflight_report_sha256'):
        raise ValueError('Full-grid diagnostic report changed after approval.')
    grid = [json.loads(s) for s in (root / 'master_grid.jsonl').read_text().splitlines() if s.strip()]
    if (report.get('status') != 'completed_diagnostics_only'
            or report.get('source_windows_scanned') != len(grid)
            or report.get('dataset_plan_sha256') != digest(plan_context(meta, grid))):
        raise ValueError('Complete raw-window diagnostics for this exact plan are required.')
    from PIL import Image
    fingerprints = [record_policy_fingerprint(r, Image.open(root / r['mask']).convert('L').tobytes(),
                                               (root / r['labels']).read_bytes()) for r in records]
    if digest(fingerprints) != report.get('record_policy_sha256'):
        raise ValueError('Exported labels/masks differ from the approved full-plan diagnostics.')
    for key in DECISIONS:
        row = approval.get('decisions', {}).get(key, {})
        if row.get('status') != 'approved' or not str(row.get('decision', '')).strip():
            raise ValueError('Exploratory decision remains pending: ' + key)
    low = approval['decisions']['low_area_policy'].get('value')
    if low not in ('retain_all_usable', 'use_exported_train_flags'):
        raise ValueError('Approve an explicit retain-all or exported-threshold low-area policy.')
    if approval['decisions']['large_fragment_policy'].get('value') != 'clipped_fragments_catalog_reference':
        raise ValueError('This adapter only implements clipped training fragments and whole-catalog reference scoring; approve those limitations explicitly or change the implementation.')
    if report.get('positive_rows_without_valid_geometric_candidates', 0):
        raise ValueError('Positive labels without valid assignment candidates require correction before exploratory training.')
    if low == 'use_exported_train_flags':
        expected = meta['config']['min_train_usable_fraction']
        if approval['decisions']['low_area_policy'].get('threshold') != expected:
            raise ValueError('Approved threshold does not match exported candidate flags.')
    return dict(status='passed', contract=CONTRACT, supervision_mode='as-provided',
                dataset_sha256=current['dataset_sha256'],
                approval_sha256=hashlib.sha256(Path(approval_path).read_bytes()).hexdigest(),
                include_low_area=low == 'retain_all_usable',
                metric_interpretation='provisional supplied-catalog reference, not unbiased physical inventory performance',
                acknowledged_limitations=list(LIMITATIONS))


def label_exploratory_metrics(metrics, protocol):
    metrics = dict(metrics)
    for key in ('AP50_101', 'mAP50_95_101', 'precision_at_conf025_IoU05', 'recall_at_conf025_IoU05',
                'recall_by_source_Diam_km_conf025_IoU05'):
        if key in metrics:
            metrics['catalog_reference_' + key] = metrics.pop(key)
    metrics.update(supervision_mode='as-provided', annotation_completeness_certified=False,
                   zero_label_negatives_verified=False, final_scientific_evaluation=False,
                   interpretation=protocol['metric_interpretation'], exploration_protocol=protocol)
    return metrics
