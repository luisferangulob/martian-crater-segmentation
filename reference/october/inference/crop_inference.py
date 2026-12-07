"""Inference only. Existing model loaders/decoders and observed-mask deduplication."""
import argparse,hashlib,json,os,sys,time,traceback
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from diameter_geometry import sparse_mask,clipping,deduplicate,save_predictions,load_predictions


def sha(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()


def write(path,value):
 path=Path(path);tmp=path.with_suffix(path.suffix+'.writing')
 tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');os.replace(tmp,path)


def starts(length,side):
 """Step at the primary stride and anchor the final window to the image edge."""
 step=side*3//4
 a=list(range(0,length-side+1,step))
 if a[-1]!=length-side:a.append(length-side)
 return a


class Predictor:
 def __init__(self,cfg,name):
  self.cfg=cfg;self.entry=cfg['models'][name];self.name=name
  self.device='cuda:0';self.kind=self.entry['kind'];self.last_check={}
  if not torch.cuda.is_available():raise RuntimeError('Quadro GPU unavailable; no CPU or methodology fallback')
  torch.set_num_threads(4)
  if self.kind=='stock':
   from ultralytics import YOLO
   from ultralytics.utils import ops
   from ultralytics.utils.tal import make_anchors
   self.ops=ops;self.anchors=make_anchors
   yolo=YOLO(self.entry['checkpoint'])
   if yolo.task!='segment' or len(yolo.names)!=1:raise ValueError('Expected one-class manual segmentation model')
   self.model=yolo.model.to(self.device).float().eval()
   self.epoch=yolo.ckpt.get('epoch');self.training_size=yolo.ckpt.get('train_args',{}).get('imgsz')
  else:
   sys.path.insert(0,cfg['existing_EH_code']);sys.path.insert(0,str(Path(cfg['existing_EH_code'])/'legacy'))
   from train_segmentation import load_model
   from segmentation_metrics import predict_item
   self.predict_item=predict_item
   self.model,saved=load_model(self.entry['checkpoint'],self.device);self.model.float().eval()
   self.epoch=saved['epoch'];self.training_size=640
   if self.epoch!=self.entry['expected_epoch']:raise ValueError('Best checkpoint epoch differs')
  import ultralytics
  if ultralytics.__version__!=self.entry['ultralytics']:raise ValueError('Installed version changed; no upgrade/fallback')
  self.metadata=dict(model=name,checkpoint=self.entry['checkpoint'],checkpoint_sha256=sha(self.entry['checkpoint']),
   checkpoint_epoch=self.epoch,training_image_size=self.training_size,ultralytics=ultralytics.__version__,
   torch=torch.__version__,GPU=torch.cuda.get_device_name(0),AMP=False,batch_size=1,
   preprocessing=self.entry['preprocessing'],settings_dir=os.environ.get('YOLO_CONFIG_DIR'))

 @torch.inference_mode()
 def predict(self,pixels,valid,tile_id):
  if self.kind=='custom':
   pixels=np.rint(np.clip((pixels.astype('float32')-27.)/(218.-27.),0,1)*255).astype('uint8')
  image=np.repeat(pixels[...,None],3,axis=2);image[~valid]=114
  tensor=torch.from_numpy(image.transpose(2,0,1).copy()).float()/255.
  if self.kind=='custom':
   item=dict(img=tensor,valid_mask=torch.from_numpy(valid.copy()[None]),record=dict(row=0,col=0,tile_id=tile_id))
   preds=self.predict_item(self.model,item,self.device,confidence=.25)
   self.last_check=dict(decoder='unchanged EH predict_item',valid_pixels=int(valid.sum()),predictions=len(preds))
  else:
   out=self.model(tensor[None].to(self.device))
   if not (isinstance(out,tuple) and len(out)==2 and isinstance(out[1],tuple) and len(out[1])==3):
    raise RuntimeError('Unexpected 8.2.103 Segment forward contract; no unmasked fallback')
   raw,(feats,coeff,protos)=out
   raw=raw.clone();h,w=valid.shape;v=torch.from_numpy(valid).to(self.device)
   xy=raw[0,:2].T.floor().long()
   inside=(xy[:,0]>=0)&(xy[:,0]<w)&(xy[:,1]>=0)&(xy[:,1]<h)
   keep=inside&v[xy[:,1].clamp(0,h-1),xy[:,0].clamp(0,w-1)]
   anchor,stride=self.anchors(feats,self.model.model[-1].stride,.5)
   axy=(anchor*stride).long()
   if len(axy)!=raw.shape[-1] or raw.shape[1]!=37:raise RuntimeError('Unexpected one-class mask output layout')
   keep &= v[axy[:,1].clamp(0,h-1),axy[:,0].clamp(0,w-1)]
   raw[0,4,~keep]=0
   det=self.ops.non_max_suppression(raw,conf_thres=.25,iou_thres=.5,nc=1,max_det=300)[0]
   preds=[]
   if len(det):
    # Same upsample-then-crop decoder as prior manual retina_masks=True inference.
    masks=self.ops.process_mask_native(protos[0],det[:,6:],det[:,:4],(h,w)).bool()
    if tuple(masks.shape[1:])!=(h,w):raise RuntimeError('Masks are not native window dimensions')
    masks &= v[None]
    for row,mask in zip(det.detach().cpu().numpy(),masks.detach().cpu().numpy()):
     p=sparse_mask(mask,score=float(row[4]),box=row[:4].astype('float64'),tile_id=tile_id)
     if p:preds.append(p)
   self.last_check=dict(decoder='8.2.103 raw Segment + pre-NMS anchor/decoded-center exclusion + process_mask_native',
    valid_pixels=int(valid.sum()),invalid_candidates_excluded=int((~keep).sum()),
    forward_shape=list(raw.shape),prototype_shape=list(protos.shape),predictions=len(preds))
  for p in preds:
   if not valid[p['y']:p['y']+p['h'],p['x']:p['x']+p['w']][p['mask']].all():
    raise RuntimeError('Prediction escaped science validity mask')
  return preds


def read_crop(root,record):
 with Image.open(root/record['image']) as pic:pixels=np.array(pic)
 with Image.open(root/record['masks']['science']) as pic:valid=np.array(pic)>0
 if pixels.shape!=(2048,2048) or pixels.dtype!=np.uint8 or valid.shape!=pixels.shape:raise ValueError('Unexpected crop encoding')
 return pixels,valid


def main():
 ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);ap.add_argument('--model',required=True);ap.add_argument('--size',type=int,default=640)
 a=ap.parse_args();cfg=json.loads(Path(a.config).read_text());run=Path(cfg['run']);root=Path(cfg['input'])
 protocol='common640' if a.size==640 else 'supplementary1024'
 if a.size not in (640,1024) or (a.size==1024 and a.model!='manual_seg'):raise ValueError('Unauthorized protocol')
 target=run/'inference'/protocol/a.model;target.mkdir(parents=True,exist_ok=True)
 records=json.loads((root/'crop_manifest.json').read_text())['records']
 predictor=Predictor(cfg,a.model);write(target/'MODEL_IDENTITY.json',predictor.metadata)
 # Exactly one brief, valid real-window compatibility check per model/protocol.
 first=records[0];pixels,valid=read_crop(root,first)
 candidates=[(x,y) for y in starts(2048,a.size) for x in starts(2048,a.size) if valid[y:y+a.size,x:x+a.size].any()]
 x,y=min(candidates,key=lambda p:abs(valid[p[1]:p[1]+a.size,p[0]:p[0]+a.size].mean()-.5))
 predictor.predict(pixels[y:y+a.size,x:x+a.size],valid[y:y+a.size,x:x+a.size],first['crop_id']+'_compat')
 torch.cuda.synchronize()
 write(target/'COMPATIBILITY_CHECK.json',dict(status='passed',crop=first['crop_id'],window=[x,y,a.size,a.size],
   native_pixels=True,mask_check='no predicted mask pixels outside science mask',**predictor.last_check))
 began=time.monotonic()
 for crop_index,r in enumerate(records):
  out=target/r['crop_id'];out.mkdir(parents=True,exist_ok=True)
  if (out/'COMPLETE.json').exists():
   print('RESUMED complete',protocol,a.model,r['crop_id'],flush=True);continue
  pixels,valid=read_crop(root,r);raw=[];skipped=0;window_count=0;maxdet_windows=0
  windows=[(x,y) for y in starts(2048,a.size) for x in starts(2048,a.size)]
  for i,(x,y) in enumerate(windows):
   tile_id=f'{r["crop_id"]}_x{x:04d}_y{y:04d}'
   cache=out/'windows'/tile_id
   if (cache/'WINDOW_DONE.json').exists():
    preds=load_predictions(cache/'masks');detail=json.loads((cache/'WINDOW_DONE.json').read_text());skipped+=int(detail['skipped'])
   else:
    cache.mkdir(parents=True,exist_ok=True);v=valid[y:y+a.size,x:x+a.size]
    preds=[]
    if v.any():preds=predictor.predict(pixels[y:y+a.size,x:x+a.size],v,tile_id)
    else:skipped+=1
    for j,p in enumerate(preds):
     mask=np.zeros((a.size,a.size),bool);mask[p['y']:p['y']+p['h'],p['x']:p['x']+p['w']]=p['mask']
     p.update(clipping(mask,x,y,2048,2048,valid=v));p['x']+=x;p['y']+=y
     p['box']=(np.asarray(p['box'])+np.array([x,y,x,y])).tolist()
     p.update(raw_id=f'w{i:03d}_p{j:03d}',tile_id=tile_id,tile_x=x,tile_y=y)
    save_predictions(cache/'masks',preds)
    write(cache/'WINDOW_DONE.json',dict(skipped=not bool(v.any()),predictions=len(preds),native_window=[x,y,a.size,a.size]))
   raw.extend(preds);window_count+=1
   if len(preds)>=300:maxdet_windows+=1
   if (i+1)%4==0:print(protocol,a.model,r['crop_id'],f'{i+1}/{len(windows)} windows',len(raw),'raw',flush=True)
  kept,dedup=deduplicate(raw);save_predictions(out/'raw_masks',raw);save_predictions(out/'retained_masks',kept)
  write(out/'DEDUPLICATION.json',dedup)
  report=dict(status='completed',crop_id=r['crop_id'],source_mosaic=r['source_filename'],model=a.model,protocol=protocol,
    image_size=a.size,stride=a.size*3//4,window_positions=windows,total_windows=window_count,
    valid_windows=window_count-skipped,skipped_invalid_windows=skipped,raw_predicted_instances=len(raw),
    retained_unique_instances=len(kept),mask_decoding_errors=0,windows_reaching_300_prediction_cap=maxdet_windows,
    science_pixels=int(valid.sum()),elapsed_protocol_seconds=time.monotonic()-began,
    overlap_edge_note='last window is edge-aligned, so final overlap can exceed nominal 25%',
    reconstruction='retained observed masks only; fragments not unioned or extrapolated into full craters')
  write(out/'COMPLETE.json',report)
  write(run/'INFERENCE_PROGRESS.json',dict(updated_utc=datetime.now(timezone.utc).isoformat(),
    phase=protocol,model=a.model,completed_crops=crop_index+1,total_crops=9,latest=report))
  print('COMPLETE',protocol,a.model,r['crop_id'],len(raw),'raw',len(kept),'retained',flush=True)
 if sha(predictor.entry['checkpoint'])!=predictor.metadata['checkpoint_sha256']:raise RuntimeError('Checkpoint changed')
 write(target/'PROTOCOL_COMPLETE.json',dict(status='completed',crop_count=9,elapsed_seconds=time.monotonic()-began))


if __name__=='__main__':main()
