"""Versioned, mask-aware YOLOv8n-seg training; no test-geography evaluation."""
import argparse
import csv
from datetime import datetime,timezone
import hashlib
import importlib.metadata
import io
import json
import os
from pathlib import Path
import random
import time
import traceback
import numpy as np
import torch
from torch.utils.data import DataLoader,Subset
from exploration_policy import preflight_training
from segmentation_core import PolygonDataset, PolygonIgnoreLoss, build_model, collate,read_json
from segmentation_metrics import evaluate,validation_truths


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(4*1024**2),b''):h.update(chunk)
    return h.hexdigest()


def write_json(path,obj):
    path=Path(path);tmp=path.with_name(path.name+'.writing')
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n');os.replace(tmp,path)


def status(run,**values):
    write_json(run/'RUN_STATUS.json',dict(updated_utc=datetime.now(timezone.utc).isoformat(),**values))


def checkpoint(model,optimizer,path,epoch,history,cfg,protocol):
    payload=dict(model_task='segment',model_arch='yolov8n-seg',
                 adapter_contract='polygon_instance_preassignment_pixel_ignore_v1',
                 state_dict={k:v.detach().cpu() for k,v in model.state_dict().items()},
                 optimizer_state_dict=optimizer.state_dict(),epoch=epoch,history=history,
                 config=cfg,source_exploration_protocol=protocol,
                 ultralytics_version=importlib.metadata.version('ultralytics'),
                 torch_rng=torch.get_rng_state(),python_rng=random.getstate())
    temp=path.with_name(path.name+'.writing');torch.save(payload,temp);os.replace(temp,path)


def load_model(path,device):
    checkpoint=torch.load(path,map_location='cpu',weights_only=True)
    if checkpoint.get('adapter_contract')!='polygon_instance_preassignment_pixel_ignore_v1':
        raise ValueError('Not this segmentation checkpoint contract')
    model=build_model();model.load_state_dict(checkpoint['state_dict']);return model.to(device),checkpoint


def validate_inputs(cfg):
    root=Path(cfg['dataset']);prepared=Path(cfg['prepared']);run=Path(cfg['experiment'])
    if root==run or root in run.parents:raise ValueError('Segmentation outputs must be outside the original dataset')
    meta=read_json(root/'project.json')
    protocol=preflight_training(root,meta,'as-provided',cfg['source_exploration_approval'],purpose='train')
    source=read_json(prepared/'source_project_snapshot.json')
    for key in ('objects','primary_truth_craters'):
        if meta[key]!=source[key]:raise ValueError('Source catalog/ownership changed since polygon derivation: '+key)
    source_records=[json.loads(s) for s in (root/'records.jsonl').read_text().splitlines() if s.strip()]
    seg_records=[json.loads(s) for s in (prepared/'segmentation_records.jsonl').read_text().splitlines() if s.strip()]
    by_key={(r['tile_id'],r['split']):r for r in source_records}
    if len(seg_records)!=4355:raise ValueError('Expected all 4355 split records')
    for r in seg_records:
        old=by_key[(r['tile_id'],r['split'])]
        for key in ('image','mask','labels','bounds','label_ids','full_view_ids','partial_tile_ids','training_eligible'):
            if r[key]!=old[key]:raise ValueError('Polygon sidecar/source record mismatch: '+key)
    manifest=read_json(prepared/'segmentation_target_manifest.json')['sha256_by_path']
    for name,expected in manifest.items():
        if sha(prepared/name)!=expected:raise ValueError('Prepared polygon artifact changed: '+name)
    protected=read_json(run/'protected_detector_and_dataset.json')
    for name,expected in protected['sha256_by_absolute_path'].items():
        if sha(name)!=expected:raise ValueError('Protected detector/source artifact changed: '+name)
    return protocol


def select_positive_dataset(cfg,full):
    manifest=read_json(cfg['training_selection_manifest'])
    if sha(cfg['training_selection_manifest'])!=cfg['training_selection_manifest_sha256']:
        raise ValueError('Selected-record manifest changed')
    expected=[(r['tile_id'],r['split']) for r in manifest['selected_records']]
    indices=[i for i,r in enumerate(full.records) if len(r['instance_ids'])>0]
    actual=[(full.records[i]['tile_id'],full.records[i]['split']) for i in indices]
    if actual!=expected or len(indices)!=396 or len(set(actual))!=396:
        raise ValueError('Positive-only loader must select exactly the intended 396 supplied-label records')
    return Subset(full,indices)


def write_history(run,history):
    write_json(run/'history.json',history)
    stream=io.StringIO();writer=csv.DictWriter(stream,fieldnames=[
        'epoch','training_records','optimizer_updates_this_epoch','optimizer_updates_cumulative','train_loss','train_box_loss','train_seg_loss','train_cls_loss','train_dfl_loss','seconds',
        'catalog_reference_mask_AP50','catalog_reference_mask_mAP50_95','mask_precision_conf025',
        'mask_recall_conf025','catalog_reference_box_AP50','catalog_reference_box_mAP50_95',
        'box_precision_conf025','box_recall_conf025','validation_unique_craters'])
    writer.writeheader()
    for row in history:
        v=row['validation'];loss=row['loss_components']
        writer.writerow(dict(epoch=row['epoch'],training_records=row['training_records'],
            optimizer_updates_this_epoch=row['optimizer_updates_this_epoch'],optimizer_updates_cumulative=row['optimizer_updates_cumulative'],train_loss=row['mean_train_loss'],
            train_box_loss=loss.get('box_loss',0),train_seg_loss=loss.get('seg_loss',0),
            train_cls_loss=loss.get('cls_loss',0),train_dfl_loss=loss.get('dfl_loss',0),seconds=row['seconds'],
            catalog_reference_mask_AP50=v['mask']['AP50'],catalog_reference_mask_mAP50_95=v['mask']['mAP50_95'],
            mask_precision_conf025=v['mask']['precision_conf025_IoU05'],mask_recall_conf025=v['mask']['recall_conf025_IoU05'],
            catalog_reference_box_AP50=v['box']['AP50'],catalog_reference_box_mAP50_95=v['box']['mAP50_95'],
            box_precision_conf025=v['box']['precision_conf025_IoU05'],box_recall_conf025=v['box']['recall_conf025_IoU05'],
            validation_unique_craters=v['unique_GT_craters']))
    tmp=run/'results.csv.writing';tmp.write_text(stream.getvalue());os.replace(tmp,run/'results.csv')


def train(cfg):
    run=Path(cfg['experiment']);device=cfg['device']
    if cfg['epochs']!=100 or cfg['batch_size']!=1 or cfg['amp'] is not False:
        raise ValueError('This experiment is explicitly 100 epochs, batch 1, AMP off')
    if (run/'last.pt').exists() or (run/'best.pt').exists():
        raise FileExistsError('Existing segmentation checkpoints preserved. Use a separately reviewed resume command, not overwrite.')
    status(run,status='validating_inputs',training_started=False)
    protocol=validate_inputs(cfg)
    random.seed(cfg['seed']);np.random.seed(cfg['seed']);torch.manual_seed(cfg['seed'])
    torch.set_num_threads(4)
    if not torch.cuda.is_available():raise RuntimeError('CUDA is unavailable in the existing environment')
    print('GPU:',torch.cuda.get_device_name(0),'capability:',torch.cuda.get_device_capability(0),flush=True)
    model=build_model(cfg['pretrained_weights']).to(device)
    criterion=PolygonIgnoreLoss(model)
    optimizer=torch.optim.AdamW(model.parameters(),lr=cfg['learning_rate'],weight_decay=cfg['weight_decay'])
    full_dataset=PolygonDataset(cfg['dataset'],cfg['prepared'],'train',augment=True)
    dataset=select_positive_dataset(cfg,full_dataset)
    loader=DataLoader(dataset,batch_size=1,shuffle=True,num_workers=cfg['workers'],collate_fn=collate,
                      pin_memory=True,persistent_workers=cfg['workers']>0)
    truths=validation_truths(cfg['dataset'],cfg['prepared'])
    history=[];best=-1.;best_epoch=None
    write_json(run/'training_protocol.json',dict(source_approval=protocol,
        user_authorization='Explicit user request following Roberto feedback: same 100-epoch polygon-mask-aware experiment, training loader restricted to 396 supplied-positive records',
        interpretation=read_json(Path(cfg['prepared'])/'polygon_interpretation.json'),
        pretrained_sha256=sha(cfg['pretrained_weights']),
        source_dataset_modified=False,retain_all_training_records=False,training_record_policy='supplied_positive_labels_only',
        selected_manifest=cfg['training_selection_manifest'],selected_manifest_sha256=cfg['training_selection_manifest_sha256'],
        training_records=396,baseline_training_records=2864,optimizer_updates_requested=39600,baseline_optimizer_updates=286400,
        validation_records=697,validation_unique_craters=44,low_area_cutoff_applied=False,
        incomplete_annotation_policy='positive tiles can still contain unannotated small craters; no verified negatives or completeness certification',
        catalog_threshold_feedback='Roberto stated >400 m; preserved source Diam_km values include sub-400 m objects, not silently filtered or rewritten',
        test_geography_used=False,
        best_checkpoint_selection='validation catalog-reference mask mAP50-95'))
    for epoch in range(1,101):
        model.train();started=time.time();running=0.;components={};steps=0
        status(run,status='training',epoch=epoch,total_epochs=100,step=0,total_steps=len(loader))
        for step,values in enumerate(loader,1):
            values={k:v.to(device,non_blocking=True) for k,v in values.items()}
            optimizer.zero_grad(set_to_none=True)
            predictions=model(values['img']);loss,parts=criterion(predictions,values);scalar=loss.sum()
            if not torch.isfinite(scalar):raise RuntimeError('Non-finite segmentation loss; no methodology fallback applied')
            scalar.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),10);optimizer.step()
            running+=float(scalar.detach());steps+=1
            for k,v in parts.items():components[k]=components.get(k,0.)+float(v)
            if step%100==0 or step==len(loader):
                print(f'Epoch {epoch}/100 step {step}/{len(loader)} loss={running/steps:.6f} elapsed={time.time()-started:.1f}s',flush=True)
                status(run,status='training',epoch=epoch,total_epochs=100,step=step,total_steps=len(loader),mean_loss=running/steps)
        status(run,status='validating',epoch=epoch,total_epochs=100)
        val=evaluate(model,cfg['dataset'],cfg['prepared'],device,truths)
        entry=dict(epoch=epoch,training_records=len(dataset),optimizer_updates_this_epoch=steps,optimizer_updates_cumulative=epoch*steps,
                   mean_train_loss=running/max(1,steps),loss_components={k:v/max(1,steps) for k,v in components.items()},
                   seconds=time.time()-started,validation=val)
        history.append(entry);score=val['mask']['mAP50_95']
        checkpoint(model,optimizer,run/'last.pt',epoch,history,cfg,protocol)
        if score>best:
            best=score;best_epoch=epoch;checkpoint(model,optimizer,run/'best.pt',epoch,history,cfg,protocol)
            write_json(run/'best_validation_metrics.json',dict(epoch=epoch,**val))
        write_history(run,history)
        print(json.dumps(dict(epoch=epoch,train_loss=entry['mean_train_loss'],mask=val['mask'],box=val['box'],best_epoch=best_epoch),allow_nan=False),flush=True)
        status(run,status='epoch_complete',epoch=epoch,total_epochs=100,best_epoch=best_epoch,best_mask_mAP50_95=best)
    # Fixed automatic completion visualization; validation only, no test selection.
    status(run,status='generating_visualizations',epoch=100,best_epoch=best_epoch)
    from visualize_segmentation import generate
    generate(cfg,run/'best.pt')
    for name,expected in read_json(run/'protected_detector_and_dataset.json')['sha256_by_absolute_path'].items():
        if sha(name)!=expected:raise RuntimeError('A protected original artifact changed during this run: '+name)
    status(run,status='completed',epoch=100,total_epochs=100,best_epoch=best_epoch,
           best_catalog_reference_mask_mAP50_95=best,visualizations=str(run/'visualizations'),
           test_geography_used=False,original_detector_preserved=True)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--config',type=Path,required=True);a=ap.parse_args()
    cfg=read_json(a.config);run=Path(cfg['experiment'])
    try:train(cfg)
    except BaseException as exc:
        status(run,status='failed',error_type=type(exc).__name__,error=str(exc),traceback=traceback.format_exc(),methodology_changed=False)
        raise


if __name__=='__main__':main()
