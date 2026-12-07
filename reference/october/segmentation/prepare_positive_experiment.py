"""External positive-record view; original records, images, masks and labels remain unchanged."""
import argparse,json,hashlib
from pathlib import Path
from collections import Counter


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def prepare(path):
    path=Path(path);cfg=json.loads(path.read_text());run=Path(cfg['experiment']);baseline=Path(cfg['baseline_experiment'])
    if run==baseline or Path(cfg['dataset']) in run.parents:raise ValueError('New independent experiment required')
    if (run/'best.pt').exists() or (run/'last.pt').exists():raise FileExistsError('Existing run/checkpoints must not be overwritten')
    old=json.loads((baseline/'training_config.json').read_text())
    fixed=('dataset','prepared','source_exploration_approval','environment','pretrained_weights','model','epochs','image_size','classes',
           'batch_size','amp','optimizer','learning_rate','weight_decay','learning_rate_schedule','workers','device','seed','gradient_clip_norm',
           'augmentations','segmentation_target','mask_loss','assignment','best_selection','validation_unique_craters','test_used')
    for name in fixed:
        if cfg[name]!=old[name]:raise ValueError('Unplanned baseline-setting change: '+name)
    for name in ('segmentation_core.py','segmentation_metrics.py','legacy/masked_yolo.py'):
        if sha(run/'code'/name)!=sha(baseline/'code'/name):raise ValueError('Loss/evaluation implementation must remain unchanged: '+name)
    rows=[json.loads(s) for s in (Path(cfg['prepared'])/'segmentation_records.jsonl').read_text().splitlines() if s.strip()]
    source=[json.loads(s) for s in (Path(cfg['dataset'])/'records.jsonl').read_text().splitlines() if s.strip()]
    by={(r['tile_id'],r['split']):r for r in source}
    train=[r for r in rows if r['split']=='train'];selected=[]
    for r in train:
        count=len([s for s in (Path(cfg['dataset'])/r['labels']).read_text().splitlines() if s.strip()])
        if count!=len(r['instance_ids']) or r['label_ids']!=r['instance_ids']:
            raise ValueError('Detection/source-polygon positive status differs: '+r['tile_id'])
        if not count:continue
        if r['label_ids']!=by[(r['tile_id'],r['split'])]['label_ids']:raise ValueError('Original record identity changed')
        selected.append({k:r[k] for k in ('tile_id','split','image','mask','labels','instance_file','instance_ids','label_ids','low_area_diagnostic')})
    if len(train)!=2864 or len(selected)!=396:raise ValueError('Expected 2864 original /396 selected training records')
    if dict(Counter(r['split'] for r in rows))!={'val':697,'test':794,'train':2864}:raise ValueError('Geographic split counts changed')
    manifest=dict(policy='at least one supplied crater annotation; no area or size cutoff; no annotation completeness claim',
        independent_variable='training-record selection only',source_train_records=2864,selected_train_records=396,
        excluded_empty_label_records=2468,selected_unique_crater_ids=sorted({i for r in selected for i in r['instance_ids']}),
        original_low_area_training_records=sum(r['low_area_diagnostic']['below_threshold'] for r in train),
        selected_low_area_training_records=sum(r['low_area_diagnostic']['below_threshold'] for r in selected),
        low_area_cutoff_applied=False,validation_records=697,validation_unique_craters=44,
        source_records_sha256=sha(Path(cfg['dataset'])/'records.jsonl'),
        source_integrity_manifest_sha256=sha(Path(cfg['dataset'])/'integrity_manifest.json'),
        polygon_records_sha256=sha(Path(cfg['prepared'])/'segmentation_records.jsonl'),
        unchanged_baseline_settings={k:old[k] for k in fixed},
        selected_records=selected,epochs=100,optimizer_updates_requested=39600,baseline_optimizer_updates=286400,
        annotations_complete=False,empty_tiles_verified_negative=False,test_geography_used=False)
    target=Path(cfg['training_selection_manifest']);target.write_text(json.dumps(manifest,indent=2)+'\n')
    cfg['training_selection_manifest_sha256']=sha(target)
    cfg['retain_low_area_train_records']=manifest['selected_low_area_training_records']
    path.write_text(json.dumps(cfg,indent=2)+'\n')
    (run/'controlled_comparison_design.json').write_text(json.dumps({k:v for k,v in manifest.items() if k!='selected_records'},indent=2)+'\n')
    print(json.dumps(dict(selected_records=396,unique_catalog_ids=len(manifest['selected_unique_crater_ids']),
        selected_low_area_records=manifest['selected_low_area_training_records'],validation_records=697,
        baseline_settings_equal=True,loss_and_evaluation_code_equal=True,source_files_modified=False),indent=2))


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);a=ap.parse_args();prepare(a.config)
