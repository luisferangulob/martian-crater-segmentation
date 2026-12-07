"""Existing training/validation loop with the isolated 512px tight-crop loader."""
import argparse,json,random,time
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from tight_crop_dataset import TightCropDataset
from segmentation_core import PolygonIgnoreLoss,build_model,collate,read_json
from segmentation_metrics import evaluate,validation_truths
from train_segmentation import validate_inputs,status,checkpoint,write_history,write_json,sha


def train(cfg):
    run=Path(cfg['experiment']);device=cfg['device']
    if (cfg['epochs'],cfg['batch_size'],cfg['amp'],cfg['image_size'])!=(100,1,False,512):raise ValueError('Unplanned training settings')
    if (run/'best.pt').exists() or (run/'last.pt').exists():raise FileExistsError('No overwrite or implicit restart')
    status(run,status='validating_inputs',training_started=False)
    approval=validate_inputs(cfg);focused=read_json(run/'focused_check_report.json')
    if focused['status']!='passed' or sha(Path(cfg['crop_dataset'])/'INTEGRITY_MANIFEST.json')!=focused['crop_manifest_sha256']:raise ValueError('Focused check does not bind current crop data')
    for name,expected in focused['code_sha256_by_path'].items():
        if sha(run/name)!=expected:raise ValueError('Checked code changed: '+name)
    random.seed(cfg['seed']);np.random.seed(cfg['seed']);torch.manual_seed(cfg['seed']);torch.set_num_threads(4)
    if not torch.cuda.is_available():raise RuntimeError('Existing CUDA stack unavailable')
    ds=TightCropDataset(cfg['crop_dataset'],augment=True)
    if len(ds)!=cfg['training_records']:raise ValueError('Final crop count differs from configuration')
    model=build_model(cfg['pretrained_weights']).to(device);model.args.imgsz=512
    criterion=PolygonIgnoreLoss(model);optimizer=torch.optim.AdamW(model.parameters(),lr=cfg['learning_rate'],weight_decay=cfg['weight_decay'])
    loader=DataLoader(ds,batch_size=1,shuffle=True,num_workers=cfg['workers'],collate_fn=collate,pin_memory=True,persistent_workers=cfg['workers']>0)
    truths=validation_truths(cfg['dataset'],cfg['prepared']);history=[];best=-1.;best_epoch=None
    protocol=dict(source_approval=approval,user_authorization='Model4 tight crater crops, 50% full-source visibility, 100 epochs; same original validation and nine-image comparison',
        interpretation=read_json(Path(cfg['prepared'])/'polygon_interpretation.json'),pretrained_sha256=sha(cfg['pretrained_weights']),
        training_policy=cfg['training_record_policy'],training_records=len(ds),crop_summary=read_json(Path(cfg['crop_dataset'])/'PREPARATION_REPORT.json'),
        optimizer_updates_requested=len(ds)*100,model3_optimizer_updates=39600,baseline_optimizer_updates=286400,
        validation_records=697,validation_unique_craters=44,validation_input_size=640,training_content_size=500,training_tensor_size=512,
        low_area_cutoff_applied=False,source_size_cutoff_applied=False,source_catalog_denominators_unchanged=True,
        annotations_complete=False,empty_labels_verified_negative=False,test_geography_used_for_selection=False,
        best_checkpoint_selection='unchanged original validation catalog-reference mask mAP50-95',
        scientific_limits=['tight crops can still contain unannotated craters','source footprints are approximate','zoom adds no physical resolution','update/context/scale budgets differ','nine scenes are exposed qualitative material'])
    write_json(run/'training_protocol.json',protocol)
    print('START MODEL4',json.dumps(dict(training_records=len(ds),optimizer_updates=len(ds)*100,gpu=torch.cuda.get_device_name(0),batch=1,amp=False,validation_records=697)),flush=True)
    for epoch in range(1,101):
        model.train();began=time.time();running=0.;components={};steps=0
        status(run,status='training',epoch=epoch,total_epochs=100,step=0,total_steps=len(loader))
        for step,batch in enumerate(loader,1):
            batch={k:v.to(device,non_blocking=True) for k,v in batch.items()};optimizer.zero_grad(set_to_none=True)
            loss,parts=criterion(model(batch['img']),batch);scalar=loss.sum()
            if not torch.isfinite(scalar):raise RuntimeError('Nonfinite loss; no methodology fallback')
            scalar.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),cfg['gradient_clip_norm']);optimizer.step()
            running+=float(scalar.detach());steps+=1
            for k,v in parts.items():components[k]=components.get(k,0.)+float(v)
            if step%50==0 or step==len(loader):
                print(f'Epoch {epoch}/100 step {step}/{len(loader)} loss={running/steps:.6f} seconds={time.time()-began:.1f}',flush=True)
                status(run,status='training',epoch=epoch,total_epochs=100,step=step,total_steps=len(loader),mean_loss=running/steps)
        status(run,status='validating',epoch=epoch,total_epochs=100)
        val=evaluate(model,cfg['dataset'],cfg['prepared'],device,truths)
        entry=dict(epoch=epoch,training_records=len(ds),optimizer_updates_this_epoch=steps,optimizer_updates_cumulative=epoch*steps,
            mean_train_loss=running/steps,loss_components={k:v/steps for k,v in components.items()},seconds=time.time()-began,validation=val)
        history.append(entry);score=val['mask']['mAP50_95'];checkpoint(model,optimizer,run/'last.pt',epoch,history,cfg,protocol)
        if score>best:
            best=score;best_epoch=epoch;checkpoint(model,optimizer,run/'best.pt',epoch,history,cfg,protocol);write_json(run/'best_validation_metrics.json',dict(epoch=epoch,**val))
        write_history(run,history)
        print(json.dumps(dict(epoch=epoch,train_loss=entry['mean_train_loss'],mask=val['mask'],box=val['box'],best_epoch=best_epoch)),flush=True)
        status(run,status='epoch_complete',epoch=epoch,total_epochs=100,best_epoch=best_epoch,best_mask_mAP50_95=best)
    status(run,status='generating_visualizations',epoch=100,best_epoch=best_epoch)
    from visualize_segmentation import generate
    generate(cfg,run/'best.pt')
    for p,h in read_json(run/'protected_detector_and_dataset.json')['sha256_by_absolute_path'].items():
        if sha(p)!=h:raise RuntimeError('Protected source changed: '+p)
    status(run,status='completed',epoch=100,total_epochs=100,best_epoch=best_epoch,best_catalog_reference_mask_mAP50_95=best,
        optimizer_updates=len(ds)*100,training_records=len(ds),test_geography_used=False,originals_preserved=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);a=ap.parse_args();train(read_json(a.config))
