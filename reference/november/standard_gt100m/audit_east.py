"""Compare shifted predictions in window coordinates and within the shared geographic view."""
import sys,json,numpy as np,torch,cv2
from pathlib import Path
from PIL import Image
import job as j
r=Path(sys.argv[1]);model,checkpoint=j.g.load_model(r/'best.pt','cuda:0');model.eval()
data=json.loads((r/'predictions/right_inference/CANDIDATES.json').read_text())
chosen=data['candidates'][:4]+[p for p in data['candidates'] if p['bbox_fill']>.95][:6]
region=j.manifest['regions']['right_inference'];ox,oy,w,h=region['window']
with np.load(region['path']) as z:im=z['img'];domain=z['domain']
rows=[]
for k,record in enumerate(chosen):
 x0,y0=map(int,record['window_origin'].split(','));sets=[];panels=[];origins=[]
 for label,dx,dy in [('original',0,0),('shifted',32,24)]:
  x=x0-ox+dx;y=y0-oy+dy
  if x<0 or y<0 or x+256>w or y+256>h:break
  it=j.g.makeitem(j.norm(im[y:y+256,x:x+256]),domain[y:y+256,x:x+256],tag=f'{x0+dx},{y0+dy}')
  pp=j.g.predictions(model,it,.25);sets.append(pp);origins.append((x0+dx,y0+dy))
  f=r/'figures'/f'east_shift_{k:02d}_{label}.png';j.g.draw(it,pp,f,f'Candidate{record["instance_id"]}; {label} native window ({x0+dx},{y0+dy})')
  panels.append(Image.open(f).copy())
 if len(sets)!=2:continue
 bounds=(x0+32,y0+24,x0+256,y0+256)
 world=[[j.g.geo(p,*origin) for p in preds] for preds,origin in zip(sets,origins)]
 comparisons=[]
 for p in world[0]:
  full=(p['x']>bounds[0] and p['y']>bounds[1] and p['x']+p['w']<bounds[2] and p['y']+p['h']<bounds[3])
  geographic=max((j.mask_iou(p,z) for z in world[1]),default=0)
  local=max((j.mask_iou(p,z) for z in [j.g.geo(v,*origins[0]) for v in sets[1]]),default=0)
  comparisons.append(dict(confidence=p['score'],geographic_iou=geographic,window_relative_iou=local,fully_in_common_view=full,high_conf_window_following=bool(p['score']>=.75 and full and local>=.8 and geographic<.35)))
 rows.append(dict(candidate_id=record['instance_id'],primary_bbox_fill=record['bbox_fill'],predictions_original=len(sets[0]),predictions_shifted=len(sets[1]),observations=comparisons))
 canvas=Image.new('RGB',(768,558))
 for n,pic in enumerate(panels):canvas.paste(pic,(0,n*279))
 canvas.save(r/'figures'/f'eastern_window_pair_{record["instance_id"]:04d}.png')
j.write(r/'EASTERN_SHIFT_AUDIT.json',dict(best_epoch=checkpoint['epoch'],pairs=rows,offset_native_pixels=[32,24],confidence=.25,rule='Evidence of window-following requires high confidence, full support in common geographic view, localIoU>=.8 and worldIoU<.35. Clipped/unobservable objects not classified as window-following.',no_training=True))
print('east shift pairs',len(rows),'strong artifacts',sum(v['high_conf_window_following'] for row in rows for v in row['observations']),flush=True)
