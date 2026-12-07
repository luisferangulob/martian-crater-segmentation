"""Model-4 derived training views; evaluation continues using original PolygonDataset."""
import json,random
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset
from segmentation_core import unpack_target


class TightCropDataset(Dataset):
    def __init__(self,root,augment=False):
        self.root=Path(root);self.augment=augment
        self.records=[json.loads(s) for s in (self.root/'crop_records.jsonl').read_text().splitlines() if s.strip()]
        if not self.records:raise ValueError('No tight crops')
    def __len__(self):return len(self.records)
    def __getitem__(self,index):
        r=self.records[index]
        image=np.asarray(Image.open(self.root/r['image']).convert('RGB')).copy()
        valid=np.asarray(Image.open(self.root/r['mask']))>0
        science=np.asarray(Image.open(self.root/r['science_mask']))>0
        ids,bboxes,masks=unpack_target(self.root/r['instance_file'])
        if image.shape!=(512,512,3) or masks.shape[1:]!=(512,512) or np.any(valid&~science):raise ValueError('Crop dimensions/validity differ')
        if ids.tolist()!=r['instance_ids'] or np.any(masks&~valid[None]):raise ValueError('Crop ID/target validity differs')
        if not len(ids) or any(2*d['final_valid_pixels']<d['full_source_pixels'] for d in r['retained_objects']):raise ValueError('Crop visibility requirement failed')
        if self.augment and random.random()<.5:
            image=np.fliplr(image);valid=np.fliplr(valid);masks=np.flip(masks,2);bboxes[:,0]=1-bboxes[:,0]
        if self.augment and random.random()<.5:
            image=np.flipud(image);valid=np.flipud(valid);masks=np.flip(masks,1);bboxes[:,1]=1-bboxes[:,1]
        image=np.ascontiguousarray(image);image[~valid]=114
        return dict(img=torch.from_numpy(image.transpose(2,0,1).copy()).float()/255,
            valid_mask=torch.from_numpy(valid.copy()[None]),masks=torch.from_numpy(masks.copy()),
            bboxes=torch.from_numpy(bboxes.copy()),cls=torch.zeros((len(ids),1),dtype=torch.float32),ids=torch.from_numpy(ids),record=r)
