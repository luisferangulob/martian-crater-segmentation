"""One contained impact experiment: LOSO feasibility, then one prospective model."""
import json,math,random,sys,traceback
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from glacier_job import makeitem,draw,geo,flat_edge,check_protected,WEIGHT_SHA
from segmentation_core import build_model,PolygonIgnoreLoss,collate
from segmentation_metrics import predict_item,sparse,mask_iou,mask_nms
from train_segmentation import checkpoint,write_json,sha

root=Path(sys.argv[1]);out=root/'preliminary_impacts'
cfg=dict(class_name='preliminary_impacts',max_epochs=24,now_use_held_out_for_checkpoint=False,partial_frozen_backbone_modules=5,learning_rate=.0005,weight_decay=.0005,input_size=512,fixed_model_pixel_scale_factor=8,amp=False,batch=1,seed=42,inference_confidence=.25,skip_final_if_no_own_positive_learning=True,pretrained_weights=str(root.parent.parent/'yolov8n-seg.pt'),class_note='Irregular impact terrain polygon; no crater-circle fit.')
def status(value,**kw):write_json(out/'RUN_STATUS.json',dict(status=value,**kw))
def pack(fid,mode='train',flip=()):
    img,valid,science,mask=data[fid]
    if mode!='train':valid=science
    if flip:img=np.flip(img,flip);valid=np.flip(valid,flip);mask=np.flip(mask,flip)
    return makeitem(img,valid,mask[None],np.array([fid],np.int64),f'impact_{fid}')
def infer(m,it,c):return predict_item(m,it,'cuda:0',confidence=c)

@torch.inference_mode()
def specs(m,fid,path):
    m.eval();it=pack(fid,'eval');pred=infer(m,it,.25);g=sparse(it['masks'][0].numpy(),0,0)
    best=max(pred,key=lambda p:mask_iou(p,g),default=None)
    draw(it,pred,path,f'Impact {fid} | fixed 40 projected m/px | input / source / candidates')
    return dict(fid=fid,best_IoU_at_conf025=mask_iou(best,g) if best else 0.,matched_confidence=best['score'] if best else None,retained=len(pred),confidence=.25,hit_at_IoU05=bool(best and mask_iou(best,g)>=.5))

@torch.inference_mode()
def shift_check(m,ids):
    """Compare repeated masks in local window coordinates and the fixed source grid."""
    m.eval();pairs=[]
    for fid in ids:
        a,v,s,g=data[fid];pred=[]
        for off in [0,64]:
            r=np.s_[off:off+448,off:off+448];it=makeitem(a[r],s[r])
            pred.append(infer(m,it,.75))
        for p in pred[0]:
            if not flat_edge(p) or not pred[1]:continue
            q=max(pred[1],key=lambda q:mask_iou(q,p))
            local=mask_iou(p,q);world=mask_iou(p,geo(q,64,64))
            pairs.append(dict(fid=fid,local_iou=local,world_iou=world,flag=bool(local>=.8 and world<.35)))
    return pairs

def fit(name,ids,held=None):
    d=out/name;d.mkdir(exist_ok=False);fig=d/'figures';fig.mkdir()
    random.seed(42);np.random.seed(42);torch.manual_seed(42)
    model=build_model(cfg['pretrained_weights']).cuda();model.names={0:cfg['class_name']};model.args.imgsz=512
    fr=model.model[:cfg['partial_frozen_backbone_modules']]
    for mod in fr:
        for p in mod.parameters():p.requires_grad_(False)
    optimizer=torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=cfg['learning_rate'],weight_decay=cfg['weight_decay'])
    criterion=PolygonIgnoreLoss(model);hist=[];stopped=False
    protocol=dict(independent_train_features=ids,held_out=held,held_out_not_used_for_training_or_selection=True,pretrained_sha256=WEIGHT_SHA,source_policy='verified real native imagery; one uniform scale; all off-glacier')
    diag=[]
    for epoch in range(1,cfg['max_epochs']+1):
        status('training',stage=name,epoch=epoch)
        model.train()
        for mod in fr:mod.eval()
        order=ids.copy();random.shuffle(order);losses=[]
        for fid in order:
            flip=tuple(i for i in (0,1) if random.random()<.5)
            batch={k:v.to('cuda:0') for k,v in collate([pack(fid,flip=flip)]).items()}
            optimizer.zero_grad(set_to_none=True);loss,_=criterion(model(batch['img']),batch);loss=loss.sum()
            assert torch.isfinite(loss).item()
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),10);optimizer.step();losses.append(float(loss.detach()))
        hist.append(dict(epoch=epoch,train_loss=float(np.mean(losses)),updates=epoch*len(ids)))
        write_json(d/'history.json',hist)
        print(name,hist[-1],flush=True)
        if epoch in (8,16,24):
            own=[specs(model,fid,fig/f'own_epoch{epoch:02d}_fid{fid}.png') for fid in ids]
            shifts=shift_check(model,ids);shiftregions={r['fid'] for r in shifts if r['flag']}
            diag.append(dict(epoch=epoch,own=own,shift_pairs=shifts,systematic_window_following=len(shiftregions)>=2))
            write_json(d/'DIAGNOSTICS.json',diag)
            if epoch>=16 and (not any(x['hit_at_IoU05'] for x in own) or len(shiftregions)>=2):
                stopped=True;break
    checkpoint(model,optimizer,d/'last.pt',epoch,hist,cfg,protocol)
    report=dict(stage=name,epochs=epoch,train_ids=ids,held_out=held,optimizer_updates=hist[-1]['updates'],stopped_for_artifacts_or_no_learning=stopped,checkpoint_rule='fixed epochs or own-training failure safeguard; never selected by held-out outcome',last_diagnostic=diag[-1])
    if held is not None:report['held_out_result']=specs(model,held,fig/f'held_fid{held}.png')
    write_json(d/'RESULT.json',report)
    return model,report

@torch.inference_mode()
def preflight():
    m=build_model(cfg['pretrained_weights']).cuda().eval();m.args.imgsz=512
    dest=out/'figures';dest.mkdir(exist_ok=True)
    for fid in data:
        it=pack(fid);b={k:v.to('cuda:0') for k,v in collate([it]).items()}
        loss,_=PolygonIgnoreLoss(m)(m(b['img'])[1],b);assert torch.isfinite(loss).all()
        draw(it,[],dest/f'preflight_impact_{fid}.png','Exact network input | full polygon and supervised context | input')
    write_json(out/'MODEL_INPUT_QA.json',dict(status='passed',fixed_scale_factor=8,six_full_annotated_targets=True,finite_loss_on_all_six=True,training_updates=0,geometry_alignment_visualized=True))

@torch.inference_mode()
def inference(m,manifest):
    m.eval();dest=out/'predictions';dest.mkdir(exist_ok=False);raw=[]
    for i,r in enumerate(manifest['inference_windows']):
        wx,wy,*_=r['window']
        with np.load(out/'inference_windows'/r['file']) as z:a,v=z['img'],z['valid']
        for p in infer(m,makeitem(a,v,tag=r['file']),.25):
            x,y=p['x'],p['y'];w,h=p['w'],p['h'];m2=p['mask'];sub=np.pad(v,1,constant_values=False)
            edge=~(sub[y:y+h,x+1:x+w+1]&sub[y+2:y+h+2,x+1:x+w+1]&sub[y+1:y+h+1,x:x+w]&sub[y+1:y+h+1,x+2:x+w+2])
            p['truncated']=bool((edge&m2).any())
            raw.append(geo(p,wx//8,wy//8))
        if i%30==0:status('inference',windows=i+1,images=len(manifest['inference_windows']),raw=len(raw))
    final=mask_nms(raw);rows=[]
    for i,p in enumerate(final,1):
        name=f'candidate_{i:06d}.npz';np.savez_compressed(dest/name,mask=p['mask'],x=p['x'],y=p['y'])
        rows.append(dict(instance_id=i,file=name,confidence=p['score'],origin_window=p['tile_id'],coarse_grid_box=p['box'].tolist(),truncated=p['truncated']))
    write_json(dest/'CANDIDATES.json',dict(status='completed',scope=manifest['inference_region_definition'],grid_factor=8,confidence=.25,raw=len(raw),retained=len(rows),candidates=rows,windows=len(manifest['inference_windows']),interpretation='Unverified off-glacier terrain candidates, not confirmed impacts. No circle fitting.'))

def main():
    global data
    manifest=json.loads((out/'DATASET_AUDIT.json').read_text());assert manifest['status']=='passed'
    assert sha(cfg['pretrained_weights'])==WEIGHT_SHA and torch.cuda.is_available();check=check_protected()
    torch.set_num_threads(4);data={}
    for r in manifest['records']:
        path=out/'dataset'/r['file'];assert sha(path)==r['sha256']
        with np.load(path) as z:data[r['fid']]=tuple(z[a] for a in ('img','valid','science','mask'))
    preflight()
    if '--verify-only' in sys.argv:return
    write_json(out/'training_config.json',cfg);results=[]
    for split in manifest['folds']:
        held=split['held_out'];m,r=fit(f'loo_fid{held}',split['train'],held);del m
        results.append(r)
        torch.cuda.empty_cache()
    write_json(out/'LOO_RESULTS.json',dict(independent_objects=6,folds=results,matched=sum(r['held_out_result']['hit_at_IoU05'] for r in results),interpretation='Descriptive six-object feasibility, fixed checkpoint, not model accuracy or quantitative generalization.'))
    m,r=fit('final_all_six',sorted(data))
    if r['stopped_for_artifacts_or_no_learning']:
        status('stopped_artifacts_or_no_learning',stage='final_all_six',epochs=r['epochs']);return
    inference(m,manifest);assert check_protected()==check
    status('training_inference_complete',stage='final_all_six',completed_folds=len(results),final_epochs=r['epochs'],protected_originals_verified=check)
if __name__=='__main__':
    try:main()
    except Exception as e:
        status('failed',error=repr(e),traceback=traceback.format_exc());raise
