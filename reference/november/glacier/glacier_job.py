"""One GPU job: archived pretrained state, native crops, masked loss and candidate inference."""
import csv,hashlib,json,math,os,random,sys,traceback
from pathlib import Path
import cv2
import numpy as np
import torch
from PIL import Image,ImageDraw
from torch.utils.data import DataLoader,Dataset

root=Path(sys.argv[1]);out=root/'on_glacier_craters'
base=root.parent.parent
sys.path[:0]=[str(root/'frozen_model5_code'),str(root/'frozen_model5_code/legacy')]
from segmentation_core import PolygonIgnoreLoss, build_model, collate
from segmentation_metrics import predict_item,mask_iou,mask_nms,sparse,summarize
from train_segmentation import checkpoint,load_model,write_json,sha

cfg=dict(class_name='on_glacier_craters',epochs_max=24,patience=7,min_epochs=9,learning_rate=.0005,weight_decay=.0005,batch=1,amp=False,seed=42,train_native_pixels=192,validation_native_pixels=192,inference_native_pixels=192,inference_stride=144,inference_confidence=.25,validation_confidence_floor=.001,mask_iou_threshold=.5,frozen_backbone_modules=5,pretrained_weights=str(base/'yolov8n-seg.pt'),notes='Geographically blocked catalog-reference validation on the annotated western complex only; no right-glacier metrics or selection. Coordinates use the audited native Mars EQC pixel grid.')
WEIGHT_SHA='a7cd8f929e1903d78a12a48efecab430209f18dc46cb96c3599a5980c63c423c'

def status(name,**extra):write_json(out/'RUN_STATUS.json',dict(status=name,**extra))
def check_protected():
    reference=json.loads((Path(os.environ['MARS_PROTECTION_MANIFEST'])).read_text())['sha256_by_absolute_path']
    for name,expected in reference.items():
        if sha(name)!=expected:raise RuntimeError('Original artifact changed: '+name)
    return len(reference)

def makeitem(image,valid,masks=None,ids=None,tag='sample'):
    h,w=image.shape;im=torch.from_numpy(np.repeat(image[None],3,axis=0).copy()).float()/255.
    if ids is None:ids=np.empty(0,np.int64);masks=np.empty((0,h,w),bool)
    boxes=[]
    for m in masks:
        y,x=np.nonzero(m);x1,x2,y1,y2=x.min(),x.max()+1,y.min(),y.max()+1
        boxes.append([(x1+x2)/(2*w),(y1+y2)/(2*h),(x2-x1)/w,(y2-y1)/h])
    return dict(img=im, valid_mask=torch.from_numpy(valid.copy()[None]), masks=torch.from_numpy(masks.copy()), cls=torch.zeros((len(ids),1)), ids=torch.from_numpy(ids.copy()), bboxes=torch.tensor(boxes,dtype=torch.float32).reshape(-1,4), record=dict(col=0,row=0,tile_id=tag))

class Data(Dataset):
    def __init__(self,records,augment=False):self.records=records;self.augment=augment
    def __len__(self):return len(self.records)
    def __getitem__(self,i):
        r=self.records[i]
        with np.load(out/'dataset'/r['file']) as p:
            a=p['img'];m=p['masks'];v=p['valid'];ids=p['ids'];science=p['science']
        assert a.shape==v.shape==science.shape==(192,192) and ids.tolist()==r['ids']
        assert not (m&~v[None]).any() and not (v&~science).any()
        if self.augment:
            axes=tuple(ii for ii in (0,1) if random.random()<.5)
            a=np.flip(a,axes);v=np.flip(v,axes);m=np.flip(m,tuple(ii+1 for ii in axes))
        return makeitem(a,v,m,ids,r['file'])

def geo(p,x,y):
    return dict(p,x=p['x']+x,y=p['y']+y,box=np.asarray(p['box'])+np.array([x,y,x,y]))

def draw(item,preds,path,title):
    a=(item['img'][0].numpy()*255).round().astype('uint8');h,w=a.shape
    baseim=Image.fromarray(a).convert('RGB')
    canvas=Image.new('RGB',(w*3,h+23),'#20242a');draw=ImageDraw.Draw(canvas);draw.text((4,4),title,fill='white')
    for n in range(3):
        pic=baseim.copy();d=ImageDraw.Draw(pic)
        if n==1:
            for m,i in zip(item['masks'].numpy(),item['ids'].numpy()):
                for c in cv2.findContours(m.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]:
                    v=c.reshape(-1,2);d.line([tuple(k) for k in np.vstack([v,v[0]])],fill='#18f9a5',width=1)
            valid=item['valid_mask'][0].numpy()
            for c in cv2.findContours(valid.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]:
                v=c.reshape(-1,2);d.line([tuple(k) for k in np.vstack([v,v[0]])],fill='#5ffbff',width=1)
        if n==2:
            for p in preds:
                for c in cv2.findContours(p['mask'].astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]:
                    v=c.reshape(-1,2)+[p['x'],p['y']];d.line([tuple(k) for k in np.vstack([v,v[0]])],fill='#ffc345',width=1)
                d.text((p['x'],max(0,p['y']-12)),f"{p['score']:.2f}",fill='#ffdf81',stroke_width=1,stroke_fill='black')
        canvas.paste(pic,(n*w,23))
    canvas.save(path)

def predictions(model,item,confidence):
    return predict_item(model,item,'cuda:0',confidence=confidence)

@torch.inference_mode()
def validate(model,data):
    model.eval();gt={};pred=[]
    for n,r in enumerate(data.records):
        it=data[n];x,y,*_=r['window']
        for i,m in zip(it['ids'].tolist(),it['masks'].numpy()):
            if i==r['fid']:
                v=sparse(m,x,y,id=str(i),diam_km=manifest['source_diameter_eq_px'][str(i)]*manifest['native_projected_m_per_pixel']/1000)
                assert v is not None;gt[i]=v
        pred.extend(geo(p,x,y) for p in predictions(model,it,.001))
    assert len(gt)==len(data)
    metrics=summarize(pred,list(gt.values()),'mask')
    operating=[p for p in mask_nms(pred) if p['score']>=.25]
    metrics['retained_at_conf025']=len(operating)
    metrics['scope']='exploratory supplied catalog, left-only geographic validation block, restricted supervision neighborhoods'
    metrics['unique_catalog_objects']=len(gt)
    return metrics

def flat_edge(p):
    m=p['mask'];h,w=m.shape
    return (p['area']/max(1,h*w)>.91 or max(m[0].sum(),m[-1].sum(),m[:,0].sum(),m[:,-1].sum())/max(h,w)>.72)

def diagnostic(model,data,epoch):
    model.eval();ids=np.linspace(0,len(data)-1,min(8,len(data)),dtype=int);seen=[];outdir=out/'figures';outdir.mkdir(exist_ok=True)
    for j in ids:
        item=data[int(j)];pred=predictions(model,item,.25);targets=[sparse(z,0,0) for z in item['masks'].numpy()]
        best=max((mask_iou(p,t) for p in pred for t in targets),default=0.)
        seen.append(dict(fid=data.records[int(j)]['fid'],best_GT_IoU=best,predictions=len(pred),flat_high_conf=sum(bool(p['score']>=.75 and flat_edge(p)) for p in pred)))
        draw(item,pred,outdir/f'train_epoch{epoch:02d}_fid{data.records[int(j)]["fid"]:03d}.png',f'Epoch {epoch}: native input | catalog + loss region | predictions')
    high=sum(x['flat_high_conf'] for x in seen)
    shift=[]
    if high>=3:
        region=manifest['regions']['left_diagnostic'];datafile=np.load(out/region['path']);im=datafile['img'];valid=datafile['domain'];ox,oy,*_=region['window']
        for j in ids:
            row=data.records[int(j)];x0,y0=row['window'][:2];segments=[]
            for dx,dy in [(0,0),(32,24)]:
                x=x0-ox+dx;y=y0-oy+dy
                if x<0 or y<0 or x+192>im.shape[1] or y+192>im.shape[0]:break
                raw=im[y:y+192,x:x+192];vv=valid[y:y+192,x:x+192]
                m=makeitem(norm(raw),vv,tag='shift')
                segments.append(predictions(model,m,.75))
            if len(segments)!=2:continue
            for p in segments[0]:
                if not flat_edge(p) or not segments[1]:continue
                b=max(segments[1],key=lambda z:mask_iou(p,z));same=mask_iou(p,b);world=mask_iou(p,geo(b,32,24))
                shift.append(dict(fid=row['fid'],local_iou=same,geographic_iou=world,window_following=same>=.8 and world<.35))
        datafile.close()
    evidence=[p for p in shift if p['window_following']]
    record=dict(epoch=epoch,own_crop_examples=seen,own_crops_matched=sum(x['best_GT_IoU']>=.5 for x in seen),shift_pairs=shift,window_following_regions=sorted({p['fid'] for p in evidence}))
    write_json(out/f'diagnostic_epoch{epoch:02d}.json',record);return record

@torch.inference_mode()
def verify(model,train,val):
    model.eval()
    for ds in (train,val):
        for i in np.linspace(0,len(ds)-1,min(4,len(ds)),dtype=int):
            it=ds[int(i)];assert tuple(it['img'].shape)==(3,192,192)
            bat={k:v.to('cuda:0') for k,v in collate([it]).items()}
            f=model(bat['img'])[1];loss,_=PolygonIgnoreLoss(model)(f,bat);assert torch.isfinite(loss).all()
    targets=out/'figures';targets.mkdir(exist_ok=True)
    for i in np.linspace(0,len(train)-1,8,dtype=int):
        it=train[int(i)];draw(it,[],targets/f'preflight_fid{train.records[int(i)]["fid"]:03d}.png','Exact network pixels | unchanged source mask (green), loss region (cyan) | input')
    write_json(out/'MODEL_INPUT_QA.json',dict(status='passed',gpu=str(torch.cuda.get_device_name()),pretrained_sha256=WEIGHT_SHA,train_records=len(train),val_records=len(val),stride8_candidate_floor=manifest['minimum_valid_stride8_anchors'],crop_transforms=['native window only','synchronized horizontal/vertical reflection during training'],inference_used_for_QA=False))

def norm(a):return np.rint(np.clip((a.astype('float32')-27)/191,0,1)*255).astype(np.uint8)

def starts(size,n,stride):
    return [0] if size<=n else sorted(set(range(0,size-n+1,stride))|{size-n})

@torch.inference_mode()
def region_inference(model,label,epoch):
    export=out/'predictions'/label;export.mkdir(parents=True)
    region=manifest['regions'][label];data=np.load(out/region['path']);im=data['img'];valid=data['domain']
    xg,yg,w,h=region['window'];n=cfg['inference_native_pixels'];s=cfg['inference_stride'];raw=[];seen=0;covered=np.zeros(valid.shape,bool)
    assert im.shape==valid.shape==(h,w)
    ys=starts(h,n,s);xs=starts(w,n,s)
    for y in ys:
        for x in xs:
            v=valid[y:y+n,x:x+n]
            if not v.any():continue
            assert v.shape==(n,n);covered[y:y+n,x:x+n]|=v
            it=makeitem(norm(im[y:y+n,x:x+n]),v,tag=f'{xg+x},{yg+y}')
            for p in predictions(model,it,.25):
                m=p['mask'];xx,yy=p['x'],p['y']
                near_window=xx<=1 or yy<=1 or xx+p['w']>=n-1 or yy+p['h']>=n-1
                rr=cv2.dilate((~v).astype(np.uint8),np.ones((3,3),np.uint8))[yy:yy+p['h'],xx:xx+p['w']]
                p['truncated']=bool(near_window or (rr.astype(bool)&m).any());p['window_boundary_touch']=near_window
                raw.append(geo(p,x+xg,y+yg))
            seen+=1
            if seen%250==0:status('inference',region=label,processed=seen,raw=len(raw),best_epoch=epoch)
    assert np.array_equal(covered,valid)
    kept=mask_nms(raw);rows=[]
    for i,p in enumerate(kept,1):
        p['instance_id']=i
        f=export/f'candidate_{i:06d}.npz';np.savez_compressed(f,mask=p['mask'],x=p['x'],y=p['y'])
        rows.append(dict(instance_id=i,file=f.name,confidence=p['score'],window_origin=p['tile_id'],global_px_xyxy=p['box'].tolist(),truncated=p['truncated'],window_boundary_touch=p['window_boundary_touch'],bbox_fill=p['area']/(p['w']*p['h'])))
    write_json(export/'CANDIDATES.json',dict(status='completed',region=label,source_valid_pixels=int(valid.sum()),total_glacier_pixels=region['domain_pixels'],covers_all_source_valid_domain=True,windows=seen,raw=len(raw),retained=len(kept),candidates=rows,confidence=.25,mask_nms_iou=.5,epoch=epoch,inference_rasters=region['source'],interpretation='Unverified candidates; no right-glacier test precision, recall or AP.'))
    data.close()
    return len(kept)

def run():
    global manifest
    manifest=json.loads((out/'DATASET_AUDIT.json').read_text());assert manifest['status']=='passed' and manifest['no_crop_geographic_overlap']
    # Any uncovered glacier geometry triggers review instead of quietly calling a partial run full coverage.
    assert manifest['regions']['right_inference']['coverage']>=.98,manifest['regions']['right_inference']
    assert torch.cuda.is_available() and sha(cfg['pretrained_weights'])==WEIGHT_SHA
    checked=check_protected()
    for r in manifest['records']:assert sha(out/'dataset'/r['file'])==r['sha256']
    random.seed(42);np.random.seed(42);torch.manual_seed(42);torch.set_num_threads(4)
    train=Data([r for r in manifest['records'] if r['split']=='train']);val=Data([r for r in manifest['records'] if r['split']=='val'])
    assert len(train)>=45 and len(val)>=16
    model=build_model(cfg['pretrained_weights']).cuda();model.names={0:cfg['class_name']};model.args.imgsz=192
    verify(model,train,val)
    if '--verify-only' in sys.argv:return
    write_json(out/'training_config.json',cfg);protocol=dict(train_ids=manifest['train_ids'],val_ids=manifest['val_ids'],right_used_for_selection=False,protected_files_checked=checked,pretrained_sha256=WEIGHT_SHA)
    drv=model.model[:cfg['frozen_backbone_modules']]
    for m in drv:
        for p in m.parameters():p.requires_grad_(False)
    optimizer=torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=cfg['learning_rate'],weight_decay=cfg['weight_decay'])
    ds=Data(train.records,augment=True);loader=DataLoader(ds,batch_size=1,shuffle=True,num_workers=0,collate_fn=collate)
    criterion=PolygonIgnoreLoss(model);best=-1.;bestep=0;hist=[];diag=None
    first_epoch=1
    if '--resume-diagnostic-failure' in sys.argv:
        # Scoped recovery: checkpoint already atomically saved after all checkpointed epoch
        # training, with no new initialization and no repeats of completed updates.
        error=json.loads((out/'DIAGNOSTIC_FAILURE_AT_EPOCH03.json').read_text())
        assert error['status']=='failed' and 'int64 is not JSON serializable' in error['error'] and 'diagnostic(' in error['traceback']
        c=torch.load(out/'last.pt',map_location='cpu',weights_only=True)
        saved_epoch=c['epoch'];assert saved_epoch==9 and c['config']==cfg and c['source_exploration_protocol']==protocol
        hist=c['history'];assert len(hist)==saved_epoch and hist[-1]['optimizer_updates']==saved_epoch*len(train)
        assert hist==json.loads((out/'history.json').read_text())
        bestep=max(hist,key=lambda z:z['mask']['mAP50_95'])['epoch']
        best=hist[bestep-1]['mask']['mAP50_95']
        assert torch.load(out/'best.pt',map_location='cpu',weights_only=True)['epoch']==bestep
        model.load_state_dict(c['state_dict']);optimizer.load_state_dict(c['optimizer_state_dict'])
        torch.set_rng_state(c['torch_rng']);random.setstate(c['python_rng']);first_epoch=saved_epoch+1
        write_json(out/'RESUME_RECEIPT.json',dict(resumed_from_epoch=saved_epoch,next_epoch=first_epoch,previous_updates=hist[-1]['optimizer_updates'],repeated_optimizer_updates=0,checkpoint_sha256=sha(out/'last.pt'),reason=error['error']))
        status('repairing_checkpoint_diagnostic',epoch=saved_epoch);diag=diagnostic(model,train,saved_epoch)
    for e in range(first_epoch,cfg['epochs_max']+1):
        model.train()
        for m in drv:m.eval()
        running=[];status('training',epoch=e)
        for batch in loader:
            b={k:v.to('cuda:0') for k,v in batch.items()};optimizer.zero_grad(set_to_none=True)
            loss,_=criterion(model(b['img']),b);loss=loss.sum()
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite training loss')
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),10);optimizer.step();running.append(float(loss.detach()))
        status('validation',epoch=e);m=validate(model,val)
        hist.append(dict(epoch=e,optimizer_updates=e*len(train),train_loss=float(np.mean(running)),mask=m));write_json(out/'history.json',hist)
        checkpoint(model,optimizer,out/'last.pt',e,hist,cfg,protocol)
        if m['mAP50_95']>best:
            best=m['mAP50_95'];bestep=e;checkpoint(model,optimizer,out/'best.pt',e,hist,cfg,protocol);write_json(out/'BEST_METRICS.json',dict(epoch=e,**m))
        print(json.dumps(hist[-1]),flush=True)
        if e in (3,6,9):
            status('diagnostics',epoch=e);diag=diagnostic(model,train,e)
        if e>=9 and (best<=1e-4 and diag and (not diag['own_crops_matched'] or len(diag['window_following_regions'])>=2)):
            status('stopped_artifacts_or_no_learning',epoch=e,best_epoch=bestep);return
        if e>=cfg['min_epochs'] and e-bestep>=cfg['patience']:break
    if best<=1e-4:
        status('stopped_no_viable_validation_overlap',epoch=len(hist),best_epoch=bestep);return
    del model,optimizer,criterion
    model,p=load_model(out/'best.pt','cuda:0');model.eval();assert p['epoch']==bestep
    for i in range(len(val)):
        if i%max(1,len(val)//6)==0:
            it=val[i];draw(it,predictions(model,it,.25),out/'figures'/f'validation_fid{val.records[i]["fid"]:03d}.png','Blocked western validation: input | labels and loss region | predictions')
    counts={r:region_inference(model,r,bestep) for r in ('left_diagnostic','right_inference')}
    assert check_protected()==checked
    status('training_inference_complete',actual_epochs=len(hist),best_epoch=bestep,retained_candidate_counts=counts,protected_originals_verified=checked)
if __name__=='__main__':
    try:run()
    except Exception as exc:
        status('failed',error=repr(exc),traceback=traceback.format_exc());raise
