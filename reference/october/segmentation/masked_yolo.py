"""Pinned YOLOv8 detector with anchor-center ignore loss and global masked metrics.

Uses Ultralytics 8.4.158 through subclassing, not a stock yolo train invocation.
Ultralytics' AGPL-3.0/commercial license applies to its dependency.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import random
import time

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from review_preflight import preflight_annotations
from exploration_policy import preflight_training, label_exploratory_metrics

import ultralytics
if ultralytics.__version__!='8.4.158':
    raise RuntimeError('This custom adapter is tested with ultralytics==8.4.158. Install that version.')
from ultralytics.cfg import get_cfg
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils.loss import v8DetectionLoss
from ultralytics.utils.tal import make_anchors
from ultralytics.utils.nms import non_max_suppression


class _MaskedBCE:
    def __init__(self,base,valid):
        self.base,self.valid=base,valid
    def __call__(self,prediction,target):
        return self.base(prediction,target)*self.valid.unsqueeze(-1).to(prediction.dtype)


class _MaskedAssignment:
    def __init__(self,base,valid):
        self.base,self.valid=base,valid
    @torch.no_grad()
    def __call__(self,scores,boxes,points,gt_labels,gt_boxes,mask_gt):
        # Physically remove invalid candidates BEFORE any top-k competition,
        # tiny-box expansion, overlap matching or target-score normalization.
        # A different index set is required for every sample in the batch.
        b,a,c=scores.shape
        if self.valid.dtype!=torch.bool or self.valid.shape!=(b,a):
            raise ValueError('Assignment validity must be a boolean [batch, anchors] tensor.')
        result=(torch.full((b,a),self.base.num_classes,device=scores.device,dtype=torch.long),
                torch.zeros_like(boxes),torch.zeros_like(scores),
                torch.zeros((b,a),device=scores.device,dtype=torch.bool),
                torch.zeros((b,a),device=scores.device,dtype=torch.long))
        saved={name:getattr(self.base,name,None) for name in ('topk','topk2','bs','n_max_boxes')}
        try:
            for sample in range(b):
                indices=self.valid[sample].nonzero(as_tuple=True)[0]
                if not len(indices):
                    continue  # no call to an assigner with an empty anchor axis
                self.base.topk=min(saved['topk'],len(indices))
                self.base.topk2=min(saved['topk2'],len(indices))
                compact=self.base(scores[sample:sample+1,indices],
                    boxes[sample:sample+1,indices],points[indices],
                    gt_labels[sample:sample+1],gt_boxes[sample:sample+1],
                    mask_gt[sample:sample+1])
                for destination,values in zip(result,compact):
                    destination[sample,indices]=values[0].to(destination.dtype)
        finally:
            for name,value in saved.items():
                if value is not None:
                    setattr(self.base,name,value)
                elif hasattr(self.base,name):
                    delattr(self.base,name)
        return result


def validate_valid_mask(mask,batch,height,width,device):
    if not isinstance(mask,torch.Tensor):
        raise ValueError('valid_mask must be a Torch tensor.')
    if mask.ndim==4 and mask.shape[1]==1:
        mask=mask[:,0]
    if mask.shape!=(batch,height,width):
        raise ValueError(f'valid_mask must have shape [{batch},1,{height},{width}] or [{batch},{height},{width}].')
    if mask.dtype!=torch.bool and not torch.all((mask==0)|(mask==1)).item():
        raise ValueError('valid_mask must be boolean or contain only finite 0/1 values.')
    return mask.to(device=device,dtype=torch.bool)


class GlacierIgnoreLoss(v8DetectionLoss):
    """Remove ignored anchors from classification, regression and normalization.

    The mask is sampled at each detector anchor's image-space center. Ignoring
    centers is the explicit detection-space policy, not a claim that a CNN has
    no receptive-field/context influence across mask boundaries. Original
    glacier and other-split textures are additionally removed from the input.
    """
    def get_assigned_targets_and_loss(self,preds,batch):
        if 'valid_mask' not in batch:
            raise ValueError('Missing valid_mask: refusing to run unmasked detection loss.')
        batch_size=preds['scores'].shape[0]
        height=int(preds['feats'][0].shape[-2]*self.stride[0])
        width=int(preds['feats'][0].shape[-1]*self.stride[0])
        mask=validate_valid_mask(batch['valid_mask'],batch_size,height,width,self.device)
        anchors,strides=make_anchors(preds['feats'],self.stride,0.5)
        points=(anchors*strides).long()
        h,w=mask.shape[-2:]
        inside=(points[:,0]>=0)&(points[:,0]<w)&(points[:,1]>=0)&(points[:,1]<h)
        valid=mask[:,points[:,1].clamp(0,h-1),points[:,0].clamp(0,w-1)]&inside[None,:]
        old_bce,old_assigner=self.bce,self.assigner
        self.bce=_MaskedBCE(old_bce,valid)
        self.assigner=_MaskedAssignment(old_assigner,valid)
        try:
            return super().get_assigned_targets_and_loss(preds,batch)
        finally:
            self.bce,self.assigner=old_bce,old_assigner


class MaskDataset(Dataset):
    def __init__(self,root,split,augment=False,include_low_area=False):
        self.root=Path(root)
        metadata=json.loads((self.root/'project.json').read_text())
        if metadata.get('dataset_schema_version')!=2:
            raise ValueError('Dataset schema 2 required. Rebuild a pilot with the corrected notebook; do not edit old metadata in place.')
        self.fill=int(metadata['config'].get('fill_value',114))
        self.records=[json.loads(line) for line in (self.root/'records.jsonl').read_text().splitlines()
                      if json.loads(line)['split']==split]
        if split=='train':
            self.records=[r for r in self.records if r['usable_loss_pixels']>0] if include_low_area else [r for r in self.records if r['training_eligible']]
        self.augment=augment
        if not self.records:
            raise ValueError(f'No usable records for split {split}. Inspect project.json.')
    def __len__(self):
        return len(self.records)
    def __getitem__(self,index):
        record=self.records[index]
        image=np.asarray(Image.open(self.root/record['image']).convert('RGB')).copy()
        mask_values=np.asarray(Image.open(self.root/record['mask']).convert('L'))
        if not np.isin(mask_values,[0,255]).all():
            raise ValueError('Disk loss mask must contain only 0/255.')
        mask=mask_values>0
        lines=(self.root/record['labels']).read_text().splitlines()
        labels=np.asarray([[float(v) for v in line.split()] for line in lines if line.strip()],dtype='float32').reshape(-1,5)
        if image.shape[:2]!=mask.shape:
            raise ValueError('Image and mask dimensions differ.')
        if labels.size:
            centers=labels[:,1:3];half=labels[:,3:5]/2
            if (not np.isfinite(labels).all() or (labels[:,0]!=0).any() or (half<=0).any()
                    or (centers-half < -1e-7).any() or (centers+half>1+1e-7).any()):
                raise ValueError('Invalid one-class normalized detection rectangles.')
        if self.augment and random.random()<.5:
            image=np.fliplr(image);mask=np.fliplr(mask)
            labels[:,1]=1-labels[:,1]
        if self.augment and random.random()<.5:
            image=np.flipud(image);mask=np.flipud(mask)
            labels[:,2]=1-labels[:,2]
        image=np.ascontiguousarray(image)
        mask=np.ascontiguousarray(mask)
        # Critical: never expose held-out geographic pixels or glacier texture
        # even when the master image on disk contains them.
        image[~mask]=self.fill
        return dict(img=torch.from_numpy(image.transpose(2,0,1).copy()).float()/255,
                    valid_mask=torch.from_numpy(mask[None].copy()),
                    cls=torch.from_numpy(labels[:,:1].copy()),
                    bboxes=torch.from_numpy(labels[:,1:].copy()),record=record)


def collate(items):
    return dict(img=torch.stack([v['img'] for v in items]),
                valid_mask=torch.stack([v['valid_mask'] for v in items]),
                cls=torch.cat([v['cls'] for v in items]),
                bboxes=torch.cat([v['bboxes'] for v in items]),
                batch_idx=torch.cat([torch.full((len(v['cls']),),i,dtype=torch.long) for i,v in enumerate(items)]))


def build_model(pretrained=True):
    model=DetectionModel('yolov8n.yaml',nc=1,ch=3,verbose=False)
    if pretrained:
        from ultralytics import YOLO
        model.load(YOLO('yolov8n.pt').model)
    model.args=get_cfg()
    model.names={0:'crater'}
    return model


def iou_one(box,targets):
    if not len(targets):
        return np.empty(0)
    lo=np.maximum(box[:2],targets[:,:2]);hi=np.minimum(box[2:],targets[:,2:])
    intersection=np.maximum(hi-lo,0).prod(1)
    union=np.prod(box[2:]-box[:2])+np.prod(targets[:,2:]-targets[:,:2],axis=1)-intersection
    return intersection/np.maximum(union,1e-12)


def average_precision(predictions,truths,threshold):
    # Single-class confidence-ordered matching; 101-point interpolated AP.
    if not len(truths):
        return None,None,None
    matched=set();tp=[]
    for prediction in predictions:
        overlap=iou_one(prediction[:4],truths)
        choices=[int(i) for i in np.argsort(-overlap) if i not in matched and overlap[i]>=threshold]
        hit=bool(choices)
        if hit:
            matched.add(choices[0])
        tp.append(float(hit))
    if not tp:
        return 0.,0.,0.
    correct=np.cumsum(tp);wrong=np.cumsum(1-np.asarray(tp))
    recall=correct/len(truths);precision=correct/np.maximum(correct+wrong,1)
    envelope=np.maximum.accumulate(precision[::-1])[::-1]
    ap=float(np.mean([envelope[recall>=r].max() if np.any(recall>=r) else 0 for r in np.linspace(0,1,101)]))
    return ap,float(precision[-1]),float(recall[-1])


def diameter_recall(predictions,truths,objects,ids):
    """Descriptive size-binned recall, not COCO area-binned AP.

    Input predictions are already confidence-filtered (.25), world-NMS merged
    and sorted. All GTs compete in one global IoU=.5 matching before binning.
    """
    matched=set()
    for prediction in predictions:
        overlap=iou_one(prediction[:4],truths)
        choices=[int(i) for i in np.argsort(-overlap) if i not in matched and overlap[i]>=.5]
        if choices:
            matched.add(choices[0])
    result={}
    edges=(0,.25,.5,1,2,5,float('inf'))
    for low,high in zip(edges[:-1],edges[1:]):
        members=[j for j,i in enumerate(ids) if objects[i].get('diam_km') is not None
                 and low<=objects[i]['diam_km']<high]
        hits=sum(i in matched for i in members)
        result[f'[{low},{high}) km']=dict(truths=len(members),matched=hits,recall=hits/len(members) if members else None)
    unknown=[j for j,i in enumerate(ids) if objects[i].get('diam_km') is None]
    hits=sum(j in matched for j in unknown)
    result['unknown_Diam_km']=dict(truths=len(unknown),matched=hits,recall=hits/len(unknown) if unknown else None)
    return result


@torch.no_grad()
def evaluate(model,root,split='val',device='cpu',confidence=.001,supervision_mode='strict',approval_path=None):
    from torchvision.ops import nms
    root=Path(root)
    metadata=json.loads((root/'project.json').read_text())
    if metadata.get('dataset_schema_version')!=2:
        raise ValueError('Schema 2 with independent primary_truth_craters is required for scoring.')
    if supervision_mode=='strict':
        if not metadata['full_grid_export'] or not metadata['config']['review_complete']:
            raise ValueError('Scientific scoring requires a full-grid export and reviewed, complete source annotations.')
        preflight_annotations(root,metadata)
        protocol=None
    else:
        protocol=preflight_training(root,metadata,supervision_mode,approval_path,purpose=split)
    dataset=MaskDataset(root,split,augment=False)
    model.to(device).eval()
    predictions=[];ignored_predictions=0
    for index in range(len(dataset)):
        item=dataset[index];record=item['record']
        raw=model(item['img'][None].to(device))
        raw=raw[0] if isinstance(raw,tuple) else raw
        # Remove ignored-center candidates BEFORE NMS. Otherwise a forbidden
        # prediction could suppress a valid neighboring prediction and then be
        # discarded itself, changing the score indirectly.
        raw=raw.clone()
        points=torch.floor(raw[0,:2].T).long()
        h,w=item['valid_mask'].shape[-2:]
        inside=(points[:,0]>=0)&(points[:,0]<w)&(points[:,1]>=0)&(points[:,1]<h)
        candidate_valid=item['valid_mask'][0].to(device)[points[:,1].clamp(0,h-1),points[:,0].clamp(0,w-1)]&inside
        ignored_predictions+=int(((raw[0,4:].amax(0)>confidence)&~candidate_valid).sum())
        raw[0,4:,~candidate_valid]=0
        detected=non_max_suppression(raw,conf_thres=confidence,iou_thres=.5,nc=1,max_det=300)[0]
        if not len(detected):
            continue
        boxes=detected[:,:5].detach().cpu().numpy().astype('float64')
        centers=np.floor((boxes[:,:2]+boxes[:,2:4])/2).astype(int)
        h,w=item['valid_mask'].shape[-2:]
        valid=(centers[:,0]>=0)&(centers[:,0]<w)&(centers[:,1]>=0)&(centers[:,1]<h)
        valid &= item['valid_mask'][0,centers[:,1].clip(0,h-1),centers[:,0].clip(0,w-1)].numpy()
        boxes=boxes[valid]
        left,bottom,right,top=record['bounds'];mpp=record['mpp']
        x1=left+boxes[:,0]*mpp;x2=left+boxes[:,2]*mpp
        y1=top-boxes[:,3]*mpp;y2=top-boxes[:,1]*mpp
        predictions.extend(np.column_stack((x1,y1,x2,y2,boxes[:,4])).tolist())
    predictions=np.asarray(predictions,dtype='float64').reshape(-1,5)
    # Merge repeated detections from overlapping tiles in world coordinates.
    if len(predictions):
        relative=predictions[:,:4].copy()
        relative-=np.tile(relative[:,:2].min(axis=0),2)
        keep=nms(torch.tensor(relative,dtype=torch.float32),torch.tensor(predictions[:,4],dtype=torch.float32),.5).numpy()
        predictions=predictions[keep]
        predictions=predictions[np.argsort(-predictions[:,4])]
    # Never shrink the scientific GT denominator to the successfully exported
    # owner IDs. Large, fragment-only and unrepresented eligible GTs remain.
    ids=metadata['primary_truth_craters'][split]
    objects={o['id']:o for o in metadata['objects']}
    truths=np.asarray([objects[i]['bounds'] for i in ids],dtype='float64').reshape(-1,4)
    aps=[average_precision(predictions,truths,float(t))[0] for t in np.linspace(.5,.95,10)]
    selected=predictions[predictions[:,4]>=.25] if len(predictions) else predictions
    _,precision,recall=average_precision(selected,truths,.5)
    metrics=dict(split=split,unique_GT_craters=len(truths),merged_predictions=len(predictions),
                 represented_owned_craters=len(metadata['actual_evaluation_craters'][split]),
                 unrepresented_truth_ids=sorted(set(ids)-set(metadata['actual_evaluation_craters'][split])),
                 ignored_raw_candidates=ignored_predictions,confidence_floor=confidence,
                 AP50_101=aps[0],mAP50_95_101=float(np.mean(aps)) if aps[0] is not None else None,
                 precision_at_conf025_IoU05=precision,recall_at_conf025_IoU05=recall,
                 scope='global single-class matching after ignore-center filtering and world-coordinate NMS',
                 full_grid_export=metadata['full_grid_export'])
    metrics['recall_by_source_Diam_km_conf025_IoU05']=diameter_recall(selected,truths,objects,ids)
    metrics['prediction_boundary_policy']='center only; retained boxes may extend into ignored terrain'
    metrics['large_object_policy']='whole eligible catalog boxes remain GT; fragment detections are not synthetically joined into invented full boxes'
    return label_exploratory_metrics(metrics,protocol) if protocol is not None else metrics


def save_checkpoint(model,path,epoch,history,protocol=None):
    torch.save(dict(state_dict={k:v.detach().cpu() for k,v in model.state_dict().items()},
                    epoch=epoch,history=history,ultralytics_version=ultralytics.__version__,
                    model_task='detect',model_arch='yolov8n',adapter_contract='preassignment_compact_v2',
                    training_protocol=protocol),path)


def load_checkpoint(path,device='cpu'):
    try:
        checkpoint=torch.load(path,map_location='cpu',weights_only=True)
    except Exception as exc:
        raise ValueError('Expected a Phase A detection state_dict checkpoint. Preserve stock segmentation checkpoints and load them with their original workflow.') from exc
    if (not isinstance(checkpoint,dict) or checkpoint.get('model_task')!='detect'
            or checkpoint.get('model_arch')!='yolov8n'
            or checkpoint.get('adapter_contract')!='preassignment_compact_v2'):
        raise ValueError('Checkpoint task/architecture/adapter contract is not the Phase A detector format.')
    model=build_model(pretrained=False)
    model.load_state_dict(checkpoint['state_dict'])
    model.training_protocol=checkpoint.get('training_protocol')
    return model.to(device)


def train(root,epochs=1,batch_size=2,workers=2,device='cuda:0',pretrained=True,supervision_mode='strict',approval_path=None):
    root=Path(root)
    metadata=json.loads((root/'project.json').read_text())
    if metadata.get('dataset_schema_version')!=2:
        raise ValueError('Corrected schema-2 dataset required; preserve older exports for audit.')
    if supervision_mode=='strict':
        if not metadata['config']['review_complete']:
            raise ValueError('Review is incomplete. A Boolean alone is insufficient: complete versioned catalog review, regenerate, and pass all bound review preflights.')
        protocol=dict(**preflight_annotations(root,metadata),supervision_mode='strict',include_low_area=False)
    else:
        protocol=preflight_training(root,metadata,supervision_mode,approval_path,purpose='train')
    if not metadata['full_grid_export']:
        raise ValueError('This is a pilot. Export the full matrix before training/scientific scoring.')
    if any(not metadata['primary_truth_craters'][s] for s in ('train','val','test')):
        raise ValueError('Every split needs eligible reviewed crater annotations. Inspect project.json before training.')
    if device.startswith('cuda'):
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA unavailable: install the Pascal-compatible PyTorch build in the notebook.')
        print('GPU:',torch.cuda.get_device_name(0),'capability:',torch.cuda.get_device_capability(0))
        print('PyTorch CUDA:',torch.version.cuda,'architectures:',torch.cuda.get_arch_list())
        test=torch.randn((32,32),device=device)
        (test@test).sum().item();torch.cuda.synchronize()
    random.seed(42);np.random.seed(42);torch.manual_seed(42)
    model=build_model(pretrained).to(device)
    criterion=GlacierIgnoreLoss(model)
    dataset=MaskDataset(root,'train',augment=True,include_low_area=protocol['include_low_area'])
    loader=DataLoader(dataset,batch_size=batch_size,shuffle=True,num_workers=workers,
                      collate_fn=collate,pin_memory=device.startswith('cuda'))
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0005)
    run=root/('masked_training_exploratory' if supervision_mode=='as-provided' else 'masked_training');run.mkdir(exist_ok=True)
    (run/'training_protocol.json').write_text(json.dumps(protocol,indent=2))
    history=[];best=-1
    for epoch in range(epochs):
        model.train();running=0;steps=0;started=time.time()
        for values in loader:
            values={k:v.to(device) for k,v in values.items()}
            # No AMP, letterbox, mosaic or arbitrary image transforms; masks and
            # labels stay aligned. Dataset flips move all three together.
            optimizer.zero_grad(set_to_none=True)
            preds=model(values['img'])
            loss,_=criterion(preds,values)
            scalar=loss.sum()
            if not torch.isfinite(scalar):
                raise RuntimeError('Non-finite loss. Inspect labels and masks.')
            scalar.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),10)
            optimizer.step();running+=float(scalar.detach());steps+=1
        val=evaluate(model,root,'val',device,supervision_mode=supervision_mode,approval_path=approval_path)
        if supervision_mode=='as-provided' and val['exploration_protocol']['approval_sha256']!=protocol['approval_sha256']:
            raise RuntimeError('Exploration approval changed during this run; preserve the run and restart with a consistent approved protocol.')
        entry=dict(epoch=epoch+1,mean_loss=running/max(1,steps),seconds=time.time()-started,validation=val)
        history.append(entry);print(json.dumps(entry),flush=True)
        save_checkpoint(model,run/'last.pt',epoch+1,history,protocol)
        score=val['catalog_reference_AP50_101' if supervision_mode=='as-provided' else 'AP50_101']
        if score is not None and score>best:
            best=score;save_checkpoint(model,run/'best.pt',epoch+1,history,protocol)
        (run/'history.json').write_text(json.dumps(history,indent=2))
    return run


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('dataset',type=Path)
    parser.add_argument('--epochs',type=int,default=1)
    parser.add_argument('--batch',type=int,default=2)
    parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--device',default='cuda:0')
    parser.add_argument('--evaluate',choices=['val','test'])
    parser.add_argument('--checkpoint',type=Path)
    parser.add_argument('--supervision-mode',choices=('strict','as-provided'),default='strict')
    parser.add_argument('--exploration-approval',type=Path)
    args=parser.parse_args()
    if args.evaluate:
        if args.checkpoint is None:
            parser.error('--checkpoint is required for evaluation')
        result=evaluate(load_checkpoint(args.checkpoint,args.device),args.dataset,args.evaluate,args.device,
                        supervision_mode=args.supervision_mode,approval_path=args.exploration_approval)
        print(json.dumps(result,indent=2))
        (args.dataset/f'{args.evaluate}_masked_metrics.json').write_text(json.dumps(result,indent=2))
    else:
        train(args.dataset,args.epochs,args.batch,args.workers,args.device,
              supervision_mode=args.supervision_mode,approval_path=args.exploration_approval)


if __name__=='__main__':
    main()
