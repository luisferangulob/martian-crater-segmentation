import sys,json,math,hashlib,csv
from pathlib import Path
import os
import numpy as np
from osgeo import ogr
root=Path(sys.argv[1]);old=Path(os.environ['MARS_PRIOR_RUN'])
from gis_windows import *
src=Sources(old);ds=ogr.Open(str(root/'eligible_and_excluded.gpkg'))
def get(name):
 return [(f.GetField('src_fid'),f.GetGeometryRef().Clone(),json.loads(f.GetField('details'))) for f in ds.GetLayerByName(name)]
eligible=get('eligible_standard_gt100m');excluded=get('excluded')
domains={r['region']:g for i,g,r in get('glaciers')}
west=domains['west'];east=domains['east'];targets=[(i,g,r) for i,g,r in eligible if r['region']=='west']
conflicts={r['eligible_fid'] for r in json.loads((root/'ANNOTATION_OVERLAPS.json').read_text())}
targets=[(i,g,r) for i,g,r in targets if i not in conflicts]
N=256;CONTEXT=10;GAP=128;wins={i:centered(g,N) for i,g,r in targets};options=[]
for axis in (0,1):
 for sign in (1,-1):
  ordered=sorted(targets,key=lambda a:sign*wins[a[0]][axis])
  for n in range(20,31):
   val={i for i,g,r in ordered[:n]};boundary=max(sign*wins[i][axis]+(N if sign==1 else 0) for i in val)
   train={i for i,g,r in ordered[n:] if sign*wins[i][axis]-(N if sign==-1 else 0)>=boundary+GAP}
   guard=set(wins)-val-train
   if len(train)<55:continue
   if any(tile_poly(wins[i]).Intersects(g) for i in train for j,g,r in targets if j in val):continue
   if any(tile_poly(wins[i]).Intersects(g) for i in val for j,g,r in targets if j in train):continue
   options.append(((len(guard),abs(n-25),axis,sign),train,val,guard,boundary))
assert options,'No sufficiently populated geographically separated split'
score,train,val,guard,boundary=min(options,key=lambda a:a[0]);axis,sign=score[-2:]
for i in train:
 for j in val:assert tile_poly(wins[i]).Distance(tile_poly(wins[j]))>=GAP*PX-1e-5
data=root/'dataset';data.mkdir();records=[];mapping={i:g for i,g,r in targets}
for fid,g,r in targets:
 if fid in guard:continue
 selected=train if fid in train else val;split='train' if fid in train else 'val';win=wins[fid];box=tile_poly(win)
 assert not box.Intersects(east)
 im,good,provenance=src.read(win);domain=rasterize([west],win,src.crs)
 assert good.all(),('Incomplete crop coverage',fid)
 ignore_shapes=[q for i,q,r in eligible+excluded if (not (r['eligible'] and r['region']=='west' and i in selected)) and q.Intersects(box)]
 ignored=rasterize(ignore_shapes,win,src.crs) if ignore_shapes else np.zeros((N,N),bool)
 ids=[];masks=[];support=np.zeros((N,N),bool)
 for i,q,rr in targets:
  if i not in selected or not q.Intersects(box):continue
  # Only complete, uncut polygons are positives; partial neighbors remain ignored.
  if not box.Contains(q):
   ignored |= rasterize([q.Buffer(CONTEXT*PX)],win,src.crs);continue
  m=rasterize([q],win,src.crs)
  if (m&ignored).any():
   if i==fid:raise RuntimeError(('focal target overlaps excluded crater neighborhood',fid))
   continue
  assert m.any() and not (m&~(good&domain)).any()
  ids.append(i);masks.append(m);support|=rasterize([q.Buffer(CONTEXT*PX)],win,src.crs)
 valid=good&domain&support&~ignored
 assert fid in ids and all(not (m&~valid).any() for m in masks)
 anchors=[]
 for i,m in zip(ids,masks):
  yy,xx=np.nonzero(m);cy,cx=np.mgrid[4:N:8,4:N:8];n=int((valid[cy,cx]&(cx>xx.min())&(cx<xx.max()+1)&(cy>yy.min())&(cy<yy.max()+1)).sum())
  assert n>0,(fid,i);anchors.append(n)
 f=data/f'{split}_{fid:03d}.npz';np.savez_compressed(f,img=normalize(im),masks=np.array(masks),valid=valid,science=good&domain,ignored=ignored,ids=np.array(ids,np.int64))
 records.append(dict(fid=fid,split=split,file=f.name,window=win,ids=ids,sha256=hashlib.sha256(f.read_bytes()).hexdigest(),valid_anchor_counts=anchors,source=provenance,full_native_footprints=True))
out=dict(status='passed',shape=N,context=CONTEXT,buffer_native_pixels=GAP,split_axis=axis,split_sign=sign,split_boundary=boundary,train_ids=sorted(train),val_ids=sorted(val),guard_ids=sorted(guard),records=records,native_m_per_pixel=PX,source_crs=src.crs,origin=[X0,Y0],class_name='STANDARD on-glacier crater >100m',diameters={str(i):r['properties']['Diam_km'] for i,g,r in targets},unsafe_overlapping_source_ids=sorted(conflicts),source_vector_count=398,east_labeled_eligible=0,east_role='inference only; no independent labeled test',loss_policy='Source nodata/off-glacier/known category+diameter exclusions/guard objects and all pixels outside 10px eligible-footprint neighborhoods ignored. Local context is not certified crater-free. Positive masks and background within each target bbox are supervised only where valid. Images remain real CTX context, no gray fill.',unannotated_background='Supplied catalog is incomplete; limited local background remains exploratory, never verified negatives.',source_rasters=[str(p) for p,*_ in src.entries])
(root/'DATASET_AUDIT.json').write_text(json.dumps(out,indent=2)+'\n')
# Reuse unchanged native full-glacier coverage prepared from the vetted source rasters.
prior=json.loads((old/'on_glacier_craters/DATASET_AUDIT.json').read_text())
out['regions']=prior['regions']
for name,r in out['regions'].items():
 assert r['coverage']>=.98
 r['path']=str(old/'on_glacier_craters'/r['path'])
(root/'DATASET_AUDIT.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps({k:v for k,v in out.items() if k not in ['records','source_crs','diameters','regions']},indent=2),flush=True)
