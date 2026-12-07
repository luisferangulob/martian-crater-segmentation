import sys,os,json,random,hashlib,traceback,time,csv,math
from pathlib import Path
import numpy as np, torch,cv2
from torch.utils.data import Dataset,DataLoader
root=Path(sys.argv[1]);old=Path(os.environ['MARS_PRIOR_RUN'])
import glacier_job as g
from segmentation_core import masked_instance_bce
from segmentation_metrics import summarize,sparse,mask_iou,mask_nms
g.out=root;g.manifest=json.loads((root/'DATASET_AUDIT.json').read_text());manifest=g.manifest
g.cfg.update(epochs_max=24,patience=6,min_epochs=9,train_native_pixels=256,validation_native_pixels=256,inference_native_pixels=256,inference_stride=192,class_name='STANDARD on-glacier crater >100m',seed=42,notes='New 398-feature catalog; strict tag standard and supplied Diam_km >.1; western spatial block validation only; east inference only. Ignore known excluded polygons; local10px supervision remains exploratory.')
cfg=g.cfg
cfg["pretrained_weights"]=os.environ["MARS_PRETRAINED_SEG_WEIGHTS"]
def write(p,x):g.write_json(p,x)
def status(s,**kw):write(root/'RUN_STATUS.json',dict(status=s,**kw))
def sha(p):return g.sha(p)
def norm(a):return np.rint(np.clip((a.astype('float32')-27)/191,0,1)*255).astype('uint8')
class Data(Dataset):
 def __init__(self,split,aug=False):self.records=[r for r in manifest['records'] if r['split']==split];self.aug=aug
 def __len__(self):return len(self.records)
 def __getitem__(self,i):
  r=self.records[i]
  with np.load(root/'dataset'/r['file']) as z:a=z['img'];v=z['valid'];m=z['masks'];ids=z['ids'];science=z['science'];ignored=z['ignored']
  assert a.shape==(256,256) and not (m&~v).any() and not (v&(~science|ignored)).any()
  if self.aug:
   axes=tuple(x for x in (0,1) if random.random()<.5)
   a=np.flip(a,axes);v=np.flip(v,axes);m=np.flip(m,tuple(x+1 for x in axes))
  return g.makeitem(a,v,m,ids,r['file'])
def truth(it,r,focal=False):
 x,y,*_=r['window'];out=[]
 for i,m in zip(it['ids'].tolist(),it['masks'].numpy()):
  if focal and i!=r['fid']:continue
  p=sparse(m,x,y,id=str(i),diam_km=manifest['diameters'][str(i)])
  yy,xx=np.nonzero(m);p['box']=np.array([xx.min()+x,yy.min()+y,xx.max()+x+1,yy.max()+y+1],float);out.append(p)
 return out
@torch.inference_mode()
def evaluate(model,ds):
 model.eval();pp=[];gt={}
 for j,r in enumerate(ds.records):
  it=ds[j];x,y,*_=r['window']
  for t in truth(it,r):gt[t['id']]=t
  pp.extend(g.geo(p,x,y) for p in g.predictions(model,it,.001))
 # all label identities that appear in these evaluation crops, exactly once
 gt=list(gt.values());oper=[p for p in mask_nms(pp) if p['score']>=.25];mt=summarize(pp,gt,'mask');bt=summarize(pp,gt,'box')
 rows=[];used=set()
 for p in sorted(oper,key=lambda z:-z['score']):
  pairs=[(mask_iou(p,t),j) for j,t in enumerate(gt) if j not in used]
  q,j=max(pairs,default=(0,None))
  if q>=.5:
   used.add(j);t=gt[j];de=2*math.sqrt(p['area']/math.pi)*manifest['native_m_per_pixel']
   rows.append(dict(id=t['id'],iou=q,confidence=p['score'],reference_diameter_m=t['diam_km']*1000,pred_projected_area_eq_m=de,projected_diameter_error_m=de-t['diam_km']*1000,diameter_caveat='Map metres only; projection scale differs from geodesic source diameter'))
 return dict(mask=mt,box=bt,truth_craters=len(gt),retained=len(oper),matched=len(used),unmatched=len(oper)-len(used),per_matched_crater=rows,scope='Exploratory supplied-catalog footprints; geographic west validation; incomplete annotations; no eastern scoring')
@torch.inference_mode()
def diagnostics(model,ds,e):
 model.eval();rows=[];folder=root/'figures';folder.mkdir(exist_ok=True)
 for j in np.linspace(0,len(ds)-1,min(8,len(ds)),dtype=int):
  j=int(j);it=ds[j];pred=g.predictions(model,it,.25);ts=truth(it,dict(window=[0,0,256,256]))
  q=max((mask_iou(p,t) for p in pred for t in ts),default=0)
  rows.append(dict(fid=ds.records[j]['fid'],predictions=len(pred),best_iou=q,flat_high_conf=int(sum(bool(p['score']>=.75 and g.flat_edge(p)) for p in pred))))
  g.draw(it,pred,folder/f'{ds.records[j]["split"]}_epoch{e:02d}_{ds.records[j]["fid"]:03d}.png','Actual native tensor | GT green, loss-valid cyan | predictions/confidence')
 write(root/f'diagnostic_{ds.records[0]["split"]}_epoch{e:02d}.json',rows)
 return rows
def preflight(model,train,val):
 for r in manifest['records']:assert sha(root/'dataset'/r['file'])==r['sha256']
 model.eval();crit=g.PolygonIgnoreLoss(model)
 for ds in (train,val):
  for j in np.linspace(0,len(ds)-1,3,dtype=int):
   it=ds[int(j)];bat={k:v.cuda() for k,v in g.collate([it]).items()}
   assert bat['img'].shape==(1,3,256,256)
   with torch.no_grad():loss,_=crit(model(bat['img'])[1],bat)
   assert torch.isfinite(loss).all()
 # Verify direct segmentation-logit gradients vanish exactly outside validity.
 a=torch.randn((1,16,16),device='cuda',requires_grad=True);v=torch.zeros_like(a,dtype=torch.bool);v[:,3:12,4:11]=True
 masked_instance_bce(a,torch.ones_like(a),v).sum().backward();assert (a.grad[~v]==0).all() and a.grad[v].abs().sum()>0
 # Actual tensor finite backward + optimizer step on a disposable copy, not the run model.
 import copy
 temp=copy.deepcopy(model);temp.train();it=train[0];bat={k:v.cuda() for k,v in g.collate([it]).items()}
 opt=torch.optim.AdamW(temp.parameters(),lr=cfg['learning_rate']);before=next(temp.parameters()).detach().clone()
 loss,_=g.PolygonIgnoreLoss(temp)(temp(bat['img']),bat);loss.sum().backward()
 assert all(torch.isfinite(p.grad).all() for p in temp.parameters() if p.grad is not None)
 opt.step();assert not torch.equal(before,next(temp.parameters()).detach())
 del temp,opt;torch.cuda.empty_cache()
 diagnostics(model,train,0);diagnostics(model,val,0)
 write(root/'MODEL_INPUT_QA.json',dict(status='passed',train_views=len(train),val_views=len(val),native_shape=256,no_resizing=True,no_padding=True,forward_backward_optimizer=True,ignored_segmentation_gradient_zero=True,pretrained_sha256=sha(cfg['pretrained_weights']),source_catalog_hashes=json.loads((root/'ATTRIBUTE_GEOGRAPHY_AUDIT.json').read_text())['source_sha256']))
def run():
 status('preflight');assert torch.cuda.is_available() and sha(cfg['pretrained_weights'])==g.WEIGHT_SHA
 torch.set_num_threads(4);random.seed(42);np.random.seed(42);torch.manual_seed(42)
 train=Data('train');val=Data('val');model=g.build_model(cfg['pretrained_weights']).cuda();model.names={0:cfg['class_name']};model.args.imgsz=256
 preflight(model,train,val) if '--resume-reporting' not in sys.argv else None
 write(root/'training_config.json',cfg)
 if '--verify-only' in sys.argv:status('preflight_passed');return
 if '--resume-reporting' not in sys.argv:
  assert not (root/'launch.lock').exists();(root/'launch.lock').write_text(str(os.getpid()))
 protocol=dict(train_ids=manifest['train_ids'],val_ids=manifest['val_ids'],guard_ids=manifest['guard_ids'],east_used_for_selection=False,pretrained_sha256=g.WEIGHT_SHA)
 for module in model.model[:cfg['frozen_backbone_modules']]:
  for p in module.parameters():p.requires_grad_(False)
 optimizer=torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=cfg['learning_rate'],weight_decay=cfg['weight_decay'])
 loader=DataLoader(Data('train',True),batch_size=1,shuffle=True,num_workers=0,collate_fn=g.collate);crit=g.PolygonIgnoreLoss(model)
 hist=[];best=-1;bestep=0;first=1
 if '--resume-reporting' in sys.argv:
  failure=json.loads((root/'DIAGNOSTIC_FAILURE_EPOCH03.json').read_text())
  assert "int64 is not JSON serializable" in failure['error'] and "diagnostics" in failure['traceback']
  c=torch.load(root/'last.pt',map_location='cpu',weights_only=True)
  assert c['epoch']==6 and c['config']==cfg and c['source_exploration_protocol']==protocol
  assert c['history']==json.loads((root/'history.json').read_text())
  assert c['history'][-1]['optimizer_updates']==6*len(train)
  model.load_state_dict(c['state_dict']);optimizer.load_state_dict(c['optimizer_state_dict'])
  hist=c['history'];bestep=max(hist,key=lambda r:r['validation']['mask']['mAP50_95'])['epoch'];best=hist[bestep-1]['validation']['mask']['mAP50_95'];first=7
  torch.set_rng_state(c['torch_rng']);random.setstate(c['python_rng'])
  diagnostics(model,train,6);diagnostics(model,val,6)
  write(root/'RESUME_RECEIPT.json',dict(completed_epochs=6,next_epoch=7,repeated_updates=0,checkpoint_sha256=sha(root/'last.pt'),fix='Cast diagnostic numpy scalar to Python int; optimizer, loss, data, selection and config unchanged. CPU/Python RNG restored; no stochastic CUDA augmentations in this pipeline.'))
 for e in range(first,cfg['epochs_max']+1):
  status('training',epoch=e);model.train()
  for module in model.model[:cfg['frozen_backbone_modules']]:module.eval()
  losses=[]
  for b in loader:
   b={k:v.cuda() for k,v in b.items()};optimizer.zero_grad(set_to_none=True);loss,_=crit(model(b['img']),b);loss=loss.sum()
   if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss')
   loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),10);optimizer.step();losses.append(float(loss.detach()))
  status('validation',epoch=e);metrics=evaluate(model,val)
  row=dict(epoch=e,optimizer_updates=e*len(train),loss=float(np.mean(losses)),validation=metrics,gpu_allocated_bytes=torch.cuda.max_memory_allocated());hist.append(row)
  write(root/'history.json',hist);g.checkpoint(model,optimizer,root/'last.pt',e,hist,cfg,protocol)
  score=metrics['mask']['mAP50_95']
  if score>best:
   best=score;bestep=e;g.checkpoint(model,optimizer,root/'best.pt',e,hist,cfg,protocol);write(root/'BEST_METRICS.json',dict(epoch=e,**metrics))
  print(json.dumps(row),flush=True)
  if e in (3,6,9):diag=diagnostics(model,train,e);diagnostics(model,val,e)
  if e>=9 and best<=1e-4:
   status('stopped_no_learning',epoch=e,best_epoch=bestep,reason='No viable geographic validation overlap after nine epochs; inspect saved diagnostics before more GPU time');return
  if e>=cfg['min_epochs'] and e-bestep>=cfg['patience']:break
 del model,optimizer,crit;torch.cuda.empty_cache()
 model,loaded=g.load_model(root/'best.pt','cuda:0');model.eval();diagnostics(model,train,bestep);diagnostics(model,val,bestep)
 write(root/'FINAL_VALIDATION.json',evaluate(model,val));write(root/'TRAIN_DIAGNOSTIC_METRICS.json',evaluate(model,train))
 # Shift native input windows over the same saved source pixels (no retraining).
 stability=[];directory=root/'shift_inputs'
 for p in sorted(directory.glob('*.npz')):
  with np.load(p) as a:
   preds=[]
   for k in ('a','b'):
    it=g.makeitem(a[k],a[k+'_valid']);x,y=a[k+'_xy'];pp=[g.geo(z,int(x),int(y)) for z in g.predictions(model,it,.25)];preds.append(pp)
   for z in preds[0]:
    q=max((mask_iou(z,t) for t in preds[1]),default=0);stability.append(dict(source=p.name,confidence=z['score'],geographic_iou=q,unstable=q<.5,x=z['x'],y=z['y']))
 write(root/'WINDOW_STABILITY.json',stability)
 # Only eastern inference: original source pixels, overlapping native windows.
 status('eastern_inference',best_epoch=bestep)
 count=g.region_inference(model,'right_inference',bestep)
 status('training_inference_complete',actual_epochs=len(hist),best_epoch=bestep,eastern_candidates=count,east_has_ground_truth=False)
if __name__=='__main__':
 try:run()
 except Exception as e:
  status('failed',error=repr(e),traceback=traceback.format_exc());raise
