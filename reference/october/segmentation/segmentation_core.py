"""YOLOv8 polygon-instance data and mask-aware loss for Ultralytics 8.4.158.

The existing detector's pre-assignment compaction is reused unchanged.
"""
import json
from pathlib import Path
import random
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
import ultralytics
from ultralytics.cfg import get_cfg
from ultralytics.nn.tasks import SegmentationModel
from ultralytics.utils.loss import v8SegmentationLoss
from ultralytics.utils.ops import crop_mask
from masked_yolo import GlacierIgnoreLoss, validate_valid_mask

if ultralytics.__version__!='8.4.158':
    raise RuntimeError('This segmentation adapter requires the existing Ultralytics 8.4.158; refusing an untested API.')


def read_json(path):return json.loads(Path(path).read_text())


def unpack_target(path):
    with np.load(path,allow_pickle=False) as d:
        h,w=map(int,d['shape']);ids=d['ids'].copy();boxes=d['bboxes'].copy()
        masks=np.unpackbits(d['masks'],axis=1,count=h*w).reshape(len(ids),h,w).astype(bool)
    return ids,boxes,masks


class PolygonDataset(Dataset):
    def __init__(self,data_root,prepared,split,augment=False):
        if split not in ('train','val','test'):raise ValueError('Unknown split')
        self.root=Path(data_root);self.prepared=Path(prepared);self.augment=augment
        self.records=[json.loads(s) for s in (self.prepared/'segmentation_records.jsonl').read_text().splitlines()
                      if s.strip() and json.loads(s)['split']==split]
        self.fill=int(read_json(self.root/'project.json')['config']['fill_value'])
        if not self.records:raise ValueError('Empty split')
        if split=='train' and (len(self.records)!=2864 or any(not r['training_eligible'] for r in self.records)):
            raise ValueError('All 2864 original training records must be retained.')
    def __len__(self):return len(self.records)
    def __getitem__(self,index):
        r=self.records[index]
        with Image.open(self.root/r['image']) as pic:image=np.asarray(pic.convert('RGB')).copy()
        with Image.open(self.root/r['mask']) as pic:v=np.asarray(pic.convert('L'))
        if not np.isin(v,[0,255]).all():raise ValueError('Non-binary source loss mask')
        valid=v>0
        with Image.open(self.root/'science_masks'/(r['tile_id']+'.png')) as pic:science=np.asarray(pic)>0
        if np.any(valid & ~science):raise ValueError('Original loss mask extends beyond the science mask')
        valid &= science
        ids,boxes,masks=unpack_target(self.prepared/r['instance_file'])
        if image.shape[:2]!=(640,640) or valid.shape!=(640,640) or masks.shape[1:]!=(640,640):
            raise ValueError('Unexpected image/mask dimensions')
        if np.any(masks & ~valid[None]):raise ValueError('Polygon target includes an excluded pixel')
        if ids.tolist()!=r['instance_ids']:raise ValueError('Crater identity/order mismatch')
        if self.augment and random.random()<.5:
            image=np.fliplr(image);valid=np.fliplr(valid);masks=np.flip(masks,axis=2);boxes[:,0]=1-boxes[:,0]
        if self.augment and random.random()<.5:
            image=np.flipud(image);valid=np.flipud(valid);masks=np.flip(masks,axis=1);boxes[:,1]=1-boxes[:,1]
        image=np.ascontiguousarray(image);image[~valid]=self.fill
        return dict(img=torch.from_numpy(image.transpose(2,0,1).copy()).float()/255,
                    valid_mask=torch.from_numpy(valid.copy()[None]),
                    masks=torch.from_numpy(masks.copy()),bboxes=torch.from_numpy(boxes.copy()),
                    cls=torch.zeros((len(ids),1),dtype=torch.float32),ids=torch.from_numpy(ids),record=r)


def collate(items):
    """Stack image and validity tensors by view, but concatenate variable numbers of instances."""
    out={k:torch.stack([v[k] for v in items]) for k in ('img','valid_mask')}
    for k in ('masks','bboxes','cls','ids'):out[k]=torch.cat([v[k] for v in items])
    out['batch_idx']=torch.cat([torch.full((len(v['ids']),),i,dtype=torch.long) for i,v in enumerate(items)])
    return out


def masked_instance_bce(logits,target,valid):
    """Per-instance BCE normalized only by supervised pixels; exactly zero outside validity."""
    values=F.binary_cross_entropy_with_logits(logits,target.float(),reduction='none')
    weight=valid.to(values.dtype)
    return (values*weight).sum((-2,-1))/weight.sum((-2,-1)).clamp_min(1)


class PolygonIgnoreLoss(GlacierIgnoreLoss,v8SegmentationLoss):
    """MRO keeps GlacierIgnoreLoss's corrected compact-before-assignment path.

    Mask BCE is evaluated at native 640px with the original loss mask and the
    matched GT crop. Upsampled prototypes retain YOLOv8's genuine instance head.
    Exclusion controls direct loss/assignment; shared CNN/prototype context can
    still cross boundaries, as in the established detector protocol.
    """
    def __init__(self,model):
        v8SegmentationLoss.__init__(self,model)
        if self.overlap:raise ValueError('Independent per-instance masks require overlap_mask=False')
    def loss(self,preds,batch):
        if not isinstance(preds['proto'],torch.Tensor):
            raise RuntimeError('Unexpected semantic/tuple prototype head; refusing unmasked semantic loss.')
        b=preds['scores'].shape[0];h,w=batch['img'].shape[-2:]
        self.pixel_valid=validate_valid_mask(batch['valid_mask'],b,h,w,self.device)
        try:return v8SegmentationLoss.loss(self,preds,batch)
        finally:self.pixel_valid=None
    def calculate_segmentation_loss(self,fg_mask,masks,target_gt_idx,target_bboxes,batch_idx,proto,pred_masks,imgsz):
        """Combine matched coefficients with prototypes to form one logit plane per anchor."""
        total=proto.sum()*0+pred_masks.sum()*0
        for i in range(len(fg_mask)):
            fg=fg_mask[i]
            if not fg.any():continue
            chosen=target_gt_idx[i,fg]
            truth=masks[batch_idx.view(-1)==i][chosen].float()
            logits=torch.einsum('in,nhw->ihw',pred_masks[i,fg],proto[i])
            if logits.shape[-2:]!=truth.shape[-2:]:raise RuntimeError('Native instance loss shape mismatch')
            valid=crop_mask(self.pixel_valid[i].to(logits.dtype)[None].expand_as(logits).clone(),target_bboxes[i,fg])>0
            total=total+masked_instance_bce(logits,truth,valid).sum()
        return total/fg_mask.sum().clamp_min(1)


def build_model(weights=None):
    model=SegmentationModel('yolov8n-seg.yaml',nc=1,ch=3,verbose=False)
    if weights is not None:
        from ultralytics import YOLO
        pretrained=YOLO(str(weights))
        if pretrained.task!='segment':raise RuntimeError('Expected actual pretrained segmentation weights')
        model.load(pretrained.model)
    model.args=get_cfg(overrides=dict(task='segment',imgsz=640,overlap_mask=False,mask_ratio=1,amp=False))
    model.names={0:'crater'}
    if model.model[-1].__class__.__name__!='Segment':raise RuntimeError('Expected YOLOv8 Segment head')
    return model
