"""Fail-closed annotation review bound to the actual exported dataset.

A Boolean is an additional gate, never annotation evidence. This checks workflow
integrity, not reviewer identity authenticity or scientific annotation accuracy.
"""
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

CONTRACT='annotation_review_bound_v1'
DECISIONS=('low_area_policy','large_fragment_policy','spatial_independence','crs_alignment')

def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def local_file(root,relative):
    rel=PurePosixPath(relative)
    if rel.is_absolute() or '..' in rel.parts:
        raise ValueError('Unsafe artifact path in review binding.')
    path=(root/str(rel)).resolve()
    if not path.is_relative_to(root.resolve()) or not path.is_file():
        raise ValueError(f'Missing or escaping review artifact: {relative}')
    return path


def binding(root,metadata,records):
    root=Path(root)
    context={k:metadata.get(k) for k in ('dataset_schema_version','adapter_contract','objects',
        'primary_truth_craters','actual_evaluation_craters','provenance','full_grid_export')}
    context['config']={k:v for k,v in metadata['config'].items() if k not in ('review_complete','output_dir','base_dir')}
    context['source_snapshot_sha256']=digest({'objects':metadata['objects'],'provenance':metadata.get('provenance')})
    context['grid_sha256']=hashlib.sha256((root/'master_grid.jsonl').read_bytes()).hexdigest()
    bound={}
    for record in records:
        key=record['tile_id']+'|'+record['split']
        if key in bound:
            raise ValueError('Duplicate tile/split review key.')
        hashes={name:hashlib.sha256(local_file(root,record[name]).read_bytes()).hexdigest()
                for name in ('image','mask','labels')}
        bound[key]=digest({'record':record,'files':hashes})
    context['records']=bound
    return dict(contract=CONTRACT,dataset_sha256=digest(context),
                source_snapshot_sha256=context['source_snapshot_sha256'],record_sha256=bound)


def write_review_templates(root,metadata,records):
    root=Path(root);contract=binding(root,metadata,records)
    metadata['annotation_review_contract']=contract
    columns=['tile_id','split','label_count','usable_loss_fraction','training_eligible',
             'dataset_sha256','record_sha256','review_status','reviewer','reviewed_at_utc','catalog_revision','notes']
    with (root/'annotation_review.csv').open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=columns);writer.writeheader()
        for r in records:
            key=r['tile_id']+'|'+r['split']
            writer.writerow(dict(tile_id=r['tile_id'],split=r['split'],label_count=len(r['label_ids']),
                usable_loss_fraction=r['usable_loss_fraction'],training_eligible=r['training_eligible'],
                dataset_sha256=contract['dataset_sha256'],record_sha256=contract['record_sha256'][key],
                review_status='pending',reviewer='',reviewed_at_utc='',catalog_revision='',notes=''))
    template=dict(contract=CONTRACT,dataset_sha256=contract['dataset_sha256'],
        source_snapshot_sha256=contract['source_snapshot_sha256'],status='pending',reviewer='',
        reviewed_at_utc='',catalog_revision='',unresolved_mandatory_issues=None,
        scope='all source annotations and unlabelled background in the declared AOI; native-resolution inspection',
        source_corrections_policy='Correct versioned source vectors and regenerate; do not patch isolated tile labels.')
    (root/'catalog_review.json').write_text(json.dumps(template,indent=2))
    (root/'scientific_decisions.json').write_text(json.dumps(dict(dataset_sha256=contract['dataset_sha256'],
        decisions={k:dict(status='pending',reviewer='',reviewed_at_utc='',decision='') for k in DECISIONS}),indent=2))
    return contract


def signed(row):
    for key in ('reviewer','reviewed_at_utc'):
        if not str(row.get(key,'')).strip():
            raise ValueError(f'Review signoff missing {key}.')
    try:
        stamp=datetime.fromisoformat(row['reviewed_at_utc'].replace('Z','+00:00'))
        if stamp.utcoffset()!=timezone.utc.utcoffset(stamp) or stamp>datetime.now(timezone.utc):
            raise ValueError()
    except (TypeError,ValueError):
        raise ValueError('Review timestamp must be a non-future ISO-8601 UTC timestamp.') from None


def preflight_annotations(root,metadata=None):
    """All exported records require mandatory review, including excluded low-area
    records and val/test. A reviewed_complete positive or verified_negative empty
    record must refer to the same versioned catalog and exact image/mask/labels.
    Pending, correction-needed, missing, duplicated and stale records all fail.
    """
    root=Path(root)
    if metadata is None:
        metadata=json.loads((root/'project.json').read_text())
    records=[json.loads(s) for s in (root/'records.jsonl').read_text().splitlines() if s.strip()]
    current=binding(root,metadata,records)
    if metadata.get('annotation_review_contract')!=current:
        raise ValueError('Review binding is missing/stale: source, metadata or artifacts changed. Regenerate from the versioned source and review again.')
    if metadata.get('provenance',{}).get('artifact_validation_only'):
        raise ValueError('Archived-pilot validation replay is not a raw-source regeneration and cannot be approved for scientific training/scoring.')
    try:
        catalog=json.loads((root/'catalog_review.json').read_text())
        with (root/'annotation_review.csv').open(newline='') as handle:
            rows=list(csv.DictReader(handle))
        decisions=json.loads((root/'scientific_decisions.json').read_text())
    except (OSError,ValueError):
        raise ValueError('Mandatory annotation-review files are missing or invalid.') from None
    if (catalog.get('contract')!=CONTRACT or catalog.get('dataset_sha256')!=current['dataset_sha256']
            or catalog.get('source_snapshot_sha256')!=current['source_snapshot_sha256']):
        raise ValueError('Catalog review refers to a different source snapshot or dataset.')
    if catalog.get('status')!='approved_complete' or type(catalog.get('unresolved_mandatory_issues')) is not int or catalog['unresolved_mandatory_issues']!=0:
        raise ValueError('Catalog review is unresolved; a Boolean cannot approve missing annotations.')
    signed(catalog)
    revision=str(catalog.get('catalog_revision','')).strip()
    if not revision:
        raise ValueError('A versioned catalog revision is required.')
    by_key={}
    for row in rows:
        key=row.get('tile_id','')+'|'+row.get('split','')
        if key in by_key:
            raise ValueError('Duplicate annotation-review row.')
        by_key[key]=row
    if set(by_key)!=set(current['record_sha256']):
        raise ValueError('Missing or extra mandatory annotation-review records.')
    unresolved=[]
    for record in records:
        key=record['tile_id']+'|'+record['split'];row=by_key[key]
        expected='reviewed_complete' if record['label_ids'] else 'verified_negative'
        if row.get('review_status')!=expected:
            unresolved.append(key);continue
        if (row.get('dataset_sha256')!=current['dataset_sha256'] or row.get('record_sha256')!=current['record_sha256'][key]
                or row.get('catalog_revision')!=revision or row.get('label_count')!=str(len(record['label_ids']))):
            raise ValueError(f'Stale or mismatched mandatory review: {key}. Regenerate/re-review changed catalogs.')
        signed(row)
    if unresolved:
        raise ValueError(f'Unresolved mandatory annotation reviews ({len(unresolved)}): '+', '.join(unresolved[:12]))
    if decisions.get('dataset_sha256')!=current['dataset_sha256']:
        raise ValueError('Scientific decisions refer to another dataset.')
    for key in DECISIONS:
        row=decisions.get('decisions',{}).get(key,{})
        if row.get('status')!='approved' or not str(row.get('decision','')).strip():
            raise ValueError(f'Scientific decision remains unresolved: {key}.')
        signed(row)
    if not metadata['config'].get('review_complete',False):
        raise ValueError('Review is incomplete: REVIEW_COMPLETE is still False.')
    return dict(status='passed',contract=CONTRACT,reviewed_records=len(records),
                dataset_sha256=current['dataset_sha256'],catalog_revision=revision)
