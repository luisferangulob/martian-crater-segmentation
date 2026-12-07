"""Unique-crater world-grid mask and box catalog-reference metrics (validation only)."""
from collections import defaultdict
import json
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from ultralytics.utils.nms import non_max_suppression
from ultralytics.utils.ops import process_mask
from ultralytics.utils.tal import make_anchors
from torchvision.ops import nms
from segmentation_core import PolygonDataset, read_json


def sparse(mask,x,y,**extra):
    yy,xx=np.nonzero(mask)
    if not len(xx):return None
    x0,x1=int(xx.min()),int(xx.max()+1);y0,y1=int(yy.min()),int(yy.max()+1)
    arr=np.ascontiguousarray(mask[y0:y1,x0:x1],dtype=bool)
    return dict(x=int(x+x0),y=int(y+y0),w=x1-x0,h=y1-y0,mask=arr,area=int(arr.sum()),**extra)


def intersection_slices(a,b):
    x=max(a['x'],b['x']);y=max(a['y'],b['y'])
    right=min(a['x']+a['w'],b['x']+b['w']);bottom=min(a['y']+a['h'],b['y']+b['h'])
    if right<=x or bottom<=y:return None
    return (slice(y-a['y'],bottom-a['y']),slice(x-a['x'],right-a['x'])),(slice(y-b['y'],bottom-b['y']),slice(x-b['x'],right-b['x']))


def mask_iou(a,b):
    """Compute pixel IoU after composing both masks in the same image grid."""
    slices=intersection_slices(a,b)
    if slices is None:return 0.
    n=np.count_nonzero(a['mask'][slices[0]] & b['mask'][slices[1]])
    return float(n/max(1,a['area']+b['area']-n))


def box_iou(a,b):
    lo=np.maximum(a[:2],b[:2]);hi=np.minimum(a[2:],b[2:])
    area=np.maximum(hi-lo,0).prod()
    return float(area/max(1e-12,np.prod(a[2:]-a[:2])+np.prod(b[2:]-b[:2])-area))


def mask_nms(predictions,threshold=.5):
    grid=defaultdict(list);kept=[]
    for p in sorted(predictions,key=lambda v:-v['score']):
        cells=[(x,y) for x in range(p['x']//640,(p['x']+p['w']-1)//640+1)
               for y in range(p['y']//640,(p['y']+p['h']-1)//640+1)]
        neighbors={i for key in cells for i in grid[key]}
        if any(mask_iou(p,kept[i])>threshold for i in neighbors):continue
        i=len(kept);kept.append(p)
        for key in cells:grid[key].append(i)
    return kept


@torch.no_grad()
def predict_item(model,item,device,confidence=.001):
    outputs=model(item['img'][None].to(device))
    if not (isinstance(outputs,tuple) and isinstance(outputs[0],tuple)):
        raise RuntimeError('Unexpected YOLOv8 segmentation inference output; no stock/unmasked fallback.')
    (raw,protos),features=outputs
    raw=raw.clone();valid=item['valid_mask'][0].to(device);h,w=valid.shape
    decoded=raw[0,:2].T.floor().long()
    inside=(decoded[:,0]>=0)&(decoded[:,0]<w)&(decoded[:,1]>=0)&(decoded[:,1]<h)
    candidate=valid[decoded[:,1].clamp(0,h-1),decoded[:,0].clamp(0,w-1)] & inside
    anchors,strides=make_anchors(features['feats'],model.model[-1].stride,.5)
    anchor_xy=(anchors*strides).long()
    if len(anchor_xy)!=raw.shape[-1]:raise RuntimeError('Inference anchor axis differs from the validated training layout')
    candidate &= valid[anchor_xy[:,1].clamp(0,h-1),anchor_xy[:,0].clamp(0,w-1)]
    raw[0,4,~candidate]=0  # class score only; preserve 32 mask coefficients
    det=non_max_suppression(raw,conf_thres=confidence,iou_thres=.5,nc=1,max_det=300)[0]
    if not len(det):return []
    masks=process_mask(protos[0],det[:,6:],det[:,:4],(h,w),upsample=True).bool()
    masks &= valid[None]
    r=item['record'];gx=int(r['col']*480);gy=int(r['row']*480)
    result=[]
    for row,mask in zip(det.detach().cpu().numpy(),masks.detach().cpu().numpy()):
        bbox=np.asarray([gx+row[0],gy+row[1],gx+row[2],gy+row[3]],dtype='float64')
        p=sparse(mask,gx,gy,score=float(row[4]),box=bbox,tile_id=r['tile_id'])
        if p is not None:result.append(p)
    return result


def validation_truths(data_root,prepared):
    metadata=read_json(Path(data_root)/'project.json');objects=read_json(Path(prepared)/'segmentation_objects.json')
    ids=metadata['primary_truth_craters']['val'];truths=[]
    mpp=metadata['summary']['output_m_per_pixel'];ox,oy=metadata['config']['grid_origin']
    for identity in ids:
        obj=objects[identity]
        with np.load(Path(prepared)/obj['mask_file'],allow_pickle=False) as d:
            shape=tuple(map(int,d['shape']));arr=np.unpackbits(d['packed'],count=int(np.prod(shape))).reshape(shape).astype(bool)
            x,y=map(int,d['xy'])
        x1,y1,x2,y2=obj['bounds']
        truths.append(dict(x=x,y=y,w=shape[1],h=shape[0],mask=arr,area=int(arr.sum()),
                           observed=np.zeros(shape,bool),id=identity,diam_km=obj['diam_km'],
                           box=np.array([(x1-ox)/mpp,(oy-y2)/mpp,(x2-ox)/mpp,(oy-y1)/mpp])))
    # Score source polygons only where the original validation loss masks permit
    # supervision. IDs with zero observable pixels remain in the denominator.
    rows=[json.loads(s) for s in (Path(prepared)/'segmentation_records.jsonl').read_text().splitlines()
          if s.strip() and json.loads(s)['split']=='val']
    for r in rows:
        view=dict(x=int(r['col']*480),y=int(r['row']*480),w=640,h=640)
        relevant=[(t,intersection_slices(t,view)) for t in truths]
        relevant=[(t,s) for t,s in relevant if s is not None]
        if not relevant:continue
        with Image.open(Path(data_root)/r['mask']) as pic:v=np.asarray(pic)>0
        for t,s in relevant:t['observed'][s[0]] |= v[s[1]]
    for t in truths:
        t['mask'] &= t.pop('observed');t['area']=int(t['mask'].sum())
    if len(truths)!=44:raise ValueError('Validation unique-crater denominator must remain 44.')
    return truths


def match_ap(iou,scores,threshold,confidence=0.):
    """Match each reference once, in the caller’s descending confidence order."""
    selected=np.flatnonzero(np.asarray(scores)>=confidence);matched=set();tp=[];matched_gt=[]
    for i in selected:
        order=np.argsort(-iou[i],kind='stable')
        hit=next((int(j) for j in order if j not in matched and iou[i,j]>=threshold),None)
        tp.append(float(hit is not None))
        if hit is not None:matched.add(hit);matched_gt.append(hit)
    count=iou.shape[1]
    if not len(tp):return 0.,0.,0.,matched
    correct=np.cumsum(tp);precision=correct/np.arange(1,len(tp)+1);recall=correct/max(count,1)
    envelope=np.maximum.accumulate(precision[::-1])[::-1]
    ap=float(np.mean([envelope[recall>=r].max() if np.any(recall>=r) else 0 for r in np.linspace(0,1,101)]))
    return ap,float(precision[-1]),float(recall[-1]),matched


def summarize(predictions,truths,kind):
    if kind=='mask':predictions=mask_nms(predictions)
    elif predictions:
        boxes=torch.tensor(np.array([p['box'] for p in predictions]),dtype=torch.float32)
        scores=torch.tensor([p['score'] for p in predictions]);indices=nms(boxes,scores,.5).numpy()
        predictions=[predictions[i] for i in indices]
    predictions=sorted(predictions,key=lambda p:-p['score']);scores=[p['score'] for p in predictions]
    overlaps=np.zeros((len(predictions),len(truths)),dtype='float32')
    for i,p in enumerate(predictions):
        for j,t in enumerate(truths):overlaps[i,j]=mask_iou(p,t) if kind=='mask' else box_iou(p['box'],t['box'])
    aps=[match_ap(overlaps,scores,float(th))[0] for th in np.linspace(.5,.95,10)]
    _,precision,recall,matched=match_ap(overlaps,scores,.5,.25)
    edges=(0,.25,.5,1,2,5,float('inf'));bins={}
    for low,hi in zip(edges[:-1],edges[1:]):
        members=[i for i,t in enumerate(truths) if t['diam_km'] is not None and low<=t['diam_km']<hi]
        hits=sum(i in matched for i in members)
        bins[f'[{low},{hi}) km']=dict(unique_craters=len(members),matched=hits,recall=hits/len(members) if members else None)
    return dict(AP50=aps[0],mAP50_95=float(np.mean(aps)),precision_conf025_IoU05=precision,
                recall_conf025_IoU05=recall,predictions_after_world_nms=len(predictions),
                recall_by_source_diameter=bins,matched_crater_ids_conf025=[truths[i]['id'] for i in sorted(matched)])


@torch.no_grad()
def evaluate(model,data_root,prepared,device,truths=None):
    model.eval();ds=PolygonDataset(data_root,prepared,'val',augment=False)
    truths=truths if truths is not None else validation_truths(data_root,prepared)
    predictions=[]
    for i in range(len(ds)):
        predictions.extend(predict_item(model,ds[i],device))
        if (i+1)%200==0:print(f'Validation inference {i+1}/{len(ds)} tiles',flush=True)
    result=dict(split='val',interpretation='exploratory supplied-catalog polygon-footprint reference',
                unique_GT_craters=len(truths),validation_records=len(ds),raw_mask_instances=len(predictions),
                mask=summarize(predictions,truths,'mask'),box=summarize(predictions,truths,'box'),
                zero_observable_truth_ids=[t['id'] for t in truths if not t['area']],
                confidence_floor=.001,mask_binary_threshold=.5,global_nms_iou=.5,
                ap_interpolation='101 recall points; IoU thresholds .50:.05:.95',
                prediction_policy='invalid anchor-center and decoded-center scores removed before tile NMS; masks intersect original loss validity; world mask/box NMS separately',
                fragment_policy='All whole eligible catalog polygons remain GT; overlapping-tile predictions are suppressed, not synthetically joined into full objects',
                annotation_completeness_certified=False,zero_labels_verified_negative=False,
                final_scientific_test_evaluation=False,test_geography_used=False)
    return result
