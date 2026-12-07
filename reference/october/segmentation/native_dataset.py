"""Native500 TIFF derivatives -> RGB512, six ignored pixels on every side.

No image resizing is called here. The image, instance, science and loss masks
undergo only integer padding and synchronized horizontal/vertical reflections.
"""
from pathlib import Path
import json,random,sys,hashlib
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset
sys.path.insert(0,str(Path(__file__).resolve().parent/'legacy'))
from segmentation_core import unpack_target

def exact_boxes(masks):
 """Derive boxes from foreground pixel edges after synchronized spatial transforms."""
 out=[]
 for m in masks:
  y,x=np.nonzero(m);x1,x2=int(x.min()),int(x.max()+1);y1,y2=int(y.min()),int(y.max()+1)
  out.append([(x1+x2)/1024,(y1+y2)/1024,(x2-x1)/512,(y2-y1)/512])
 return np.asarray(out,dtype='float32').reshape(-1,4)

class NativeCraterDataset(Dataset):
 def __init__(self,root,augment=False):
  self.root=Path(root);self.augment=augment
  self.records=[json.loads(s) for s in (self.root/'crop_records.jsonl').read_text().splitlines() if s.strip()]
  if not self.records:raise ValueError('No prepared native crops')
  manifest=json.loads((self.root/'INTEGRITY_MANIFEST.json').read_text())['sha256_by_path']
  for name,expected in manifest.items():
   if hashlib.sha256((self.root/name).read_bytes()).hexdigest()!=expected:raise ValueError('Prepared crop changed: '+name)
  if any(r['split']!='train' or r['resize_factor']!=1 or r['content_size']!=500 for r in self.records):raise ValueError('Not a native500 train crop manifest')
 def __len__(self):return len(self.records)
 def get(self,index,hflip=False,vflip=False):
  r=self.records[index];image=np.asarray(Image.open(self.root/r['image']).convert('RGB')).copy()
  valid=np.asarray(Image.open(self.root/r['mask']))>0;science=np.asarray(Image.open(self.root/r['science_mask']))>0
  source=np.asarray(Image.open(self.root/r['source_valid']))>0
  ids,original_boxes,masks=unpack_target(self.root/r['instance_file'])
  if image.shape!=(500,500,3) or masks.shape!=(len(ids),500,500) or ids.tolist()!=r['instance_ids']:raise ValueError('Image/target contract differs')
  if np.any(valid&~science) or np.any(valid&~source) or np.any(masks&~valid[None]):raise ValueError('Loss target outside permitted pixels')
  image[~valid]=114
  image=np.pad(image,((6,6),(6,6),(0,0)),constant_values=114)
  valid=np.pad(valid,((6,6),(6,6)),constant_values=False);masks=np.pad(masks,((0,0),(6,6),(6,6)),constant_values=False)
  if hflip:image=np.fliplr(image);valid=np.fliplr(valid);masks=np.flip(masks,2)
  if vflip:image=np.flipud(image);valid=np.flipud(valid);masks=np.flip(masks,1)
  boxes=exact_boxes(masks)
  return dict(img=torch.from_numpy(image.transpose(2,0,1).copy()).float()/255,valid_mask=torch.from_numpy(valid.copy()[None]),
              masks=torch.from_numpy(masks.copy()),bboxes=torch.from_numpy(boxes),cls=torch.zeros((len(ids),1),dtype=torch.float32),ids=torch.from_numpy(ids),record=r)
 def __getitem__(self,index):return self.get(index,self.augment and random.random()<.5,self.augment and random.random()<.5)
