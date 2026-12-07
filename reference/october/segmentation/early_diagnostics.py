"""Inference-only safeguards on fixed training and validation examples.

No optimizer, backward call, resizing, test selection or change to evaluation.
The stop test requires both persistent near-zero overlap and geographic
window-following evidence; rectangular mask edges alone are insufficient.
"""
import json,math,random,hashlib
from pathlib import Path
import numpy as np
import torch
import cv2
from PIL import Image,ImageDraw
from native_dataset import NativeCraterDataset
from segmentation_core import PolygonDataset
from segmentation_metrics import predict_item,sparse,mask_iou
from train_segmentation import write_json,sha


def local_item(item,key):
    value=dict(item);value['record']=dict(row=0,col=0,tile_id=key)
    return value


def truths(item):
    return [p for i,m in zip(item['ids'],item['masks']) if (p:=sparse(m.numpy(),0,0,id=int(i))) is not None]


def geometry(p):
    m=p['mask'];h,w=m.shape
    def run(a):
        d=np.diff(np.r_[False,a,False].astype('int8'))
        return int(max(np.flatnonzero(d==-1)-np.flatnonzero(d==1),default=0))
    edge=max(run(m[0]),run(m[-1]),run(m[:,0]),run(m[:,-1]))
    return dict(width_px=w,height_px=h,area_px=p['area'],equivalent_diameter_px=2*math.sqrt(p['area']/math.pi),bbox_fill=p['area']/(w*h),longest_straight_edge_fraction=edge/max(h,w),confidence=p['score'])


def center(p):
    y,x=np.nonzero(p['mask']);return np.array([p['x']+x.mean(),p['y']+y.mean()])


def render(path,item,pred,title):
    a=np.rint(item['img'].numpy().transpose(1,2,0)*255).astype('uint8');h,w=a.shape[:2]
    gt=truths(item);canvas=Image.new('RGB',(w*3,h+55),'#222222')
    for column,label in enumerate(['Actual network input','Source target footprints (green)','Predicted masks / boxes / confidence']):
        image=Image.fromarray(a.copy());draw=ImageDraw.Draw(image)
        shapes=gt if column==1 else pred if column==2 else []
        for p in shapes:
            color='#00ff55' if column==1 else '#ffad20'
            contours=cv2.findContours(p['mask'].astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]
            for contour in contours:
                xy=contour.reshape(-1,2)+[p['x'],p['y']]
                if len(xy)>1:draw.line([tuple(map(int,q)) for q in np.vstack([xy,xy[0]])],fill=color,width=2)
            if column==2:
                draw.rectangle(tuple(map(float,p['box'])),outline='#44ccff',width=1)
                draw.text((p['x'],max(0,p['y']-12)),f"{p['score']:.3f}",fill='white',stroke_fill='black',stroke_width=1)
            elif column==1:draw.text((p['x'],p['y']),f"C{p['id']}",fill='white',stroke_fill='black',stroke_width=1)
        canvas.paste(image,(column*w,55));ImageDraw.Draw(canvas).text((column*w+5,30),label,fill='white')
    ImageDraw.Draw(canvas).text((5,7),title+' | conf>=.25 | approximate/incomplete catalog footprints',fill='white')
    canvas.save(path)


def quantify(item,pred):
    gt=truths(item);used=set();ious=[];hits=[]
    for p in sorted(pred,key=lambda x:-x['score']):
        candidates=[(mask_iou(p,t),i) for i,t in enumerate(gt) if i not in used]
        score,i=max(candidates,default=(0,None))
        if score>=.5:used.add(i);ious.append(score);hits.append(gt[i]['id'])
    return dict(GT_instances=len(gt),matched_instances=len(used),matched_ids=hits,recall=len(used)/max(1,len(gt)),predictions_conf025=len(pred),predictions_conf075=sum(p['score']>=.75 for p in pred),precision=len(used)/len(pred) if pred else 0.,matched_mask_IoU=ious,GT_best_IoU=[max((mask_iou(p,t) for p in pred),default=0.) for t in gt],GT_equivalent_diameter_px=[2*math.sqrt(t['area']/math.pi) for t in gt],predicted_geometry=[geometry(p) for p in pred])


def stop_decision(epoch,history,shift):
    late=history[-10:]
    nearzero=bool(len(late)==10 and all(r['validation']['mask']['AP50']<.001 and r['validation']['mask']['mAP50_95']<.0001 and len(r['validation']['mask']['matched_crater_ids_conf025'])<=1 for r in late))
    artifact=shift.get('systematic_window_following',False)
    return dict(stop=bool(epoch==25 and nearzero and artifact),epoch=epoch,persistent_near_zero_latest_10_epochs=nearzero,systematic_window_following=artifact,rule='Only epoch25; latest10 mask AP50<.001 AND mAP50-95<.0001 AND <=1/44 matches, AND >=3 high-confidence repeated local mask pairs across >=2 train regions, local IoU>=.8, world IoU<.5, local centroids<=12px after native128/96 window shift. No stop for low mAP or straight edges alone.')


def shift_test(model,examples,device,out):
    pairs=[];regions=set()
    for name,item in examples:
        predictions=[]
        for label,(x,y) in zip(['A','B'],[(0,0),(128,96)]):
            sub={k:item[k][...,y:y+512,x:x+512].clone() for k in ('img','valid_mask','masks')}
            sub['ids']=item['ids'];sub['record']=dict(row=0,col=0,tile_id=name+'_'+label)
            p=predict_item(model,sub,device,confidence=.25);predictions.append(p)
            render(out/(name+'_shift_'+label+'.png'),sub,p,name+f' native512 window origin {x},{y}')
        a,b=predictions
        for p in a:
            if p['score']<.75:continue
            candidates=[q for q in b if q['score']>=.75]
            if not candidates:continue
            q=max(candidates,key=lambda q:mask_iou(p,q));local=mask_iou(p,q);worldq=dict(q,x=q['x']+128,y=q['y']+96)
            world=mask_iou(p,worldq);distance=float(np.linalg.norm(center(p)-center(q)))
            repeat=local>=.8 and world<.5 and distance<=12
            if repeat:regions.add(name)
            pairs.append(dict(region=name,local_shape_IoU=local,geographic_mask_IoU=world,local_center_distance_px=distance,geographic_center_displacement_px=(center(worldq)-center(p)).tolist(),confidence_A=p['score'],confidence_B=q['score'],window_following=repeat))
    n=sum(p['window_following'] for p in pairs)
    return dict(performed=True,training_regions_only=True,source_pixel_resize=1.,shift_pixels=[128,96],pairs=pairs,window_following_pairs=n,affected_regions=sorted(regions),systematic_window_following=n>=3 and len(regions)>=2)


@torch.inference_mode()
def snapshot(model,cfg,epoch,history,limited=False,label=None,checkpoint_path=None):
    root=Path(cfg['experiment']);out=root/'diagnostics'/(label or f'epoch_{epoch:03d}');out.mkdir(parents=True,exist_ok=False)
    py=random.getstate();npstate=np.random.get_state();tc=torch.get_rng_state();cu=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []
    before={n:b.detach().clone() for n,b in model.named_buffers()};was_training=model.training
    checkpoint=Path(checkpoint_path) if checkpoint_path else root/'last.pt';checkpoint_hash=sha(checkpoint) if checkpoint.exists() else None
    try:
        model.eval();ds=NativeCraterDataset(cfg['crop_dataset']);parents=PolygonDataset(cfg['dataset'],cfg['prepared'],'train',False);val=PolygonDataset(cfg['dataset'],cfg['prepared'],'val',False)
        selection=json.loads((root/'inputs/TENSOR_AUDIT_SELECTION.json').read_text())['indices']
        selection=selection[:2] if limited else selection[:12]
        groups=[];parent_examples=[];seen=set()
        for idx in selection:
            item=ds.get(idx);r=item['record'];key=r['crop_id'];groups.append(('training',key,local_item(item,key)))
            focal=r['focal_ids'][0];candidates=[(i,z) for i,z in enumerate(parents.records) if focal in z['instance_ids']]
            candidates.sort(key=lambda x:(focal not in x[1]['full_view_ids'],-x[1]['usable_loss_fraction']))
            if candidates:
                i,z=candidates[0];name=z['tile_id']
                if name not in seen:
                    seen.add(name);native=local_item(parents[i],name);groups.append(('native_source_region',name,native));parent_examples.append((name,native))
        names=sorted((Path(cfg['canonical_preparation'])/'verification_tensors/validation640').glob('*.npz'))
        for path in names[:(1 if limited else 6)]:
            i=next(i for i,r in enumerate(val.records) if r['tile_id']==path.stem);groups.append(('validation640',path.stem,local_item(val[i],path.stem)))
        rows=[];suspicious=0
        for group,name,item in groups:
            preds=predict_item(model,item,cfg['device'],confidence=.25)
            stats=quantify(item,preds);rows.append(dict(group=group,image=name,**stats))
            suspicious+=sum(g['confidence']>=.75 and (g['longest_straight_edge_fraction']>=.5 or g['bbox_fill']>=.85) for g in stats['predicted_geometry'])
            render(out/(group+'_'+name+'.png'),item,preds,f'Epoch {epoch} | {group} | {name}')
            np.savez_compressed(out/(group+'_'+name+'_tensor.npz'),img=item['img'].numpy(),valid=item['valid_mask'].numpy(),GT_masks=item['masks'].numpy(),GT_ids=item['ids'].numpy())
        shift=shift_test(model,parent_examples[:4],cfg['device'],out) if suspicious>=3 else dict(performed=False,reason='Fewer than3 high-confidence straight-edge or high-fill masks in fixed samples',systematic_window_following=False)
        decision=stop_decision(epoch,history,shift)
        assert all(torch.equal(before[n],b) for n,b in model.named_buffers()),'Diagnostics changed model buffers'
        assert not checkpoint_hash or sha(checkpoint)==checkpoint_hash,'Diagnostics changed checkpoint'
        report=dict(status='passed',epoch=epoch,checkpoint=str(checkpoint) if checkpoint.exists() else 'prelaunch pretrained forward-only check',checkpoint_sha256=checkpoint_hash,training_loss=history[-1]['mean_train_loss'] if history else None,validation=history[-1]['validation'] if history else None,examples=rows,suspicious_geometry_count=suspicious,shifted_windows=shift,decision=decision,optimizer_updates=0,backward_calls=0,source_resize=1.,model_buffers_unchanged=True,interpretation='Diagnostic samples only; not independent accuracy or certified crater rims. Validation checkpoint selection remains unchanged 697/44 evaluation.')
        write_json(out/'SNAPSHOT.json',report);print('EARLY_DIAGNOSTIC',json.dumps(dict(epoch=epoch,path=str(out),decision=decision)),flush=True)
        return report
    finally:
        random.setstate(py);np.random.set_state(npstate);torch.set_rng_state(tc)
        if cu:torch.cuda.set_rng_state_all(cu)
        model.train(was_training)
