"""Native TIFF-only crater views. Preparation only; no optimizer or model imports.

Full original polygons are transformed using the frozen spherical Mars EQC
conversion. A native pixel always remains one content pixel. All candidate
windows and exceptions are recorded, including the complete source denominator.
"""
import argparse, hashlib, json, math, sys
from collections import Counter
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import rasterio
from rasterio.features import rasterize
from rasterio.transform import from_origin
from rasterio.windows import Window
import shapefile
from shapely.geometry import shape, box, mapping
from shapely.affinity import affine_transform
from shapely.ops import unary_union
from shapely import normalize

N=500; PAD=6; SIZE=512

def dump(p,o): Path(p).write_text(json.dumps(o,indent=2,allow_nan=False)+'\n')
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for a in iter(lambda:f.read(8*1024*1024),b''):h.update(a)
 return h.hexdigest()
def boxes(masks,n=500):
 out=[]
 for m in masks:
  yy,xx=np.nonzero(m); x1,x2=int(xx.min()),int(xx.max()+1);y1,y2=int(yy.min()),int(yy.max()+1)
  out.append([(x1+x2)/2/n,(y1+y2)/2/n,(x2-x1)/n,(y2-y1)/n])
 return np.asarray(out,dtype='float32').reshape(-1,4)
def clip_raster(mask,rect,w):
 out=np.zeros((N,N),bool);a,b=max(rect[0],w[0]),max(rect[1],w[1]);c,d=min(rect[2],w[0]+N),min(rect[3],w[1]+N)
 if c>a and d>b:out[b-w[1]:d-w[1],a-w[0]:c-w[0]]=mask[b-rect[1]:d-rect[1],a-rect[0]:c-rect[0]]
 return out

def project_vectors(root,meta):
 k=3396190*math.pi/180
 reader=shapefile.Reader(str(root/'inputs/source_vectors/CRATER_EHellas_subregion1.shp'))
 polys=[]
 for i,s in enumerate(reader.shapes()):
  raw=shape(s.__geo_interface__)
  digest=hashlib.sha256(normalize(raw).wkb).hexdigest()
  assert digest==meta['objects'][i]['source_geometry_sha256'],('source geometry hash',i)
  p=affine_transform(raw,[1/math.cos(math.radians(-43)),0,0,1,104*k,0])
  assert np.max(np.abs(np.array(p.bounds)-meta['objects'][i]['bounds']))<1e-6,('transformation',i)
  polys.append(p)
 units=shapefile.Reader(str(root/'inputs/source_vectors/preliminary_units_v2_d.shp'))
 names=[r.as_dict()['Area_Name'].strip() for r in units.records()]
 selected=[i for i,n in enumerate(names) if n=='LDA' or n.startswith('LDA ')]
 assert selected==meta['provenance']['lda_selection']['selected_source_rows']
 lda=unary_union([affine_transform(shape(units.shape(i).__geo_interface__),[k,0,0,k,0,0]) for i in selected])
 return polys,lda

class SourceReader:
 def __init__(self,root,meta,paths):
  self.meta=meta;self.mpp=meta['summary']['native_m_per_pixel'];self.ox,self.oy=meta['config']['grid_origin'];self.sources=[];self.proofs=[]
  for entry in meta['provenance']['rasters']:
   name=Path(entry['path']).name
   if name not in paths:continue
   p=Path(paths[name]);s=rasterio.open(p)
   assert (s.width,s.height)==(entry['width'],entry['height']) and s.count==1
   assert np.allclose(s.bounds,entry['bounds'],rtol=0,atol=1e-5)
   assert abs(s.transform.a-self.mpp)<1e-8 and abs(s.transform.e+self.mpp)<1e-8 and s.transform.b==s.transform.d==0
   gx=int(round((s.transform.c-self.ox)/self.mpp));gy=int(round((self.oy-s.transform.f)/self.mpp))
   assert abs((s.transform.c-self.ox)/self.mpp-gx)<1e-5 and abs((self.oy-s.transform.f)/self.mpp-gy)<1e-5
   self.sources.append((name,p,s,gx,gy))
   proof=dict(filename=name,path=str(p.resolve()),original_manifest_path=entry['path'],bytes=p.stat().st_size,sha256=sha(p),
       width=s.width,height=s.height,count=s.count,dtype=s.dtypes[0],nodata=s.nodata,transform=list(s.transform)[:6],crs_wkt=s.crs.to_wkt(),global_pixel_origin=[gx,gy],header_matches_original_manifest=True)
   self.proofs.append(proof)
 def read(self,w):
  x,y=w;arr=np.zeros((N,N),np.uint8);valid=np.zeros((N,N),bool);reads=[]
  for name,p,s,gx,gy in self.sources:
   a,b=max(x,gx),max(y,gy);c,d=min(x+N,gx+s.width),min(y+N,gy+s.height)
   if c<=a or d<=b:continue
   win=Window(a-gx,b-gy,c-a,d-b);v=s.read(1,window=win,masked=True)
   dest=(slice(b-y,d-y),slice(a-x,c-x));take=~np.ma.getmaskarray(v)&np.isfinite(v.data)&~valid[dest]
   arr[dest][take]=v.data[take];valid[dest]|=take
   reads.append(dict(source_filename=name,path=str(p),window=dict(x=a-gx,y=b-gy,width=c-a,height=d-b),destination=[a-x,b-y,c-a,d-b],resampling='none',out_shape_used=False))
  return arr,valid,reads

def choose_candidates(poly,rect,identity):
 x1,y1,x2,y2=rect;cx=(x1+x2)/2;cy=(y1+y2)/2
 # Integer candidate origins; the preferred center position varies by identity.
 rng=np.random.default_rng(42+identity);fx,fy=rng.uniform(.35,.65,2);want=(round(cx-fx*N),round(cy-fy*N))
 def axis(a,b,c,t):
  if b-a<=N:
   lo=b-N;hi=a
  else:lo=a;hi=b-N
  vals=set(int(round(v)) for v in np.linspace(lo,hi,17));vals.update([int(lo),int(hi),int(round(c-N/2)),int(np.clip(t,lo,hi))])
  return sorted(vals)
 xx=axis(x1,x2,cx,want[0]);yy=axis(y1,y2,cy,want[1])
 return sorted(((x,y) for x in xx for y in yy),key=lambda w:(w[0]-want[0])**2+(w[1]-want[1])**2),want

def prepare(root,source_paths):
 meta=json.loads((root/'inputs/source_project_snapshot.json').read_text());objects=json.loads((root/'inputs/segmentation_objects.json').read_text());obj={o['id']:o for o in objects}
 polys,lda=project_vectors(root,meta);mpp=meta['summary']['output_m_per_pixel'];ox,oy=meta['config']['grid_origin']
 aoi=box(min(p.bounds[0] for p in polys),min(p.bounds[1] for p in polys),max(p.bounds[2] for p in polys),max(p.bounds[3] for p in polys));xmin,ymin,xmax,ymax=aoi.bounds
 train_hi=xmin+.7*(xmax-xmin)
 source=SourceReader(root,meta,source_paths)
 coverage=unary_union([box(*s.bounds) for _,_,s,_,_ in source.sources])
 dump(root/'source_access/VERIFIED_SOURCES.json',source.proofs)
 whole={};rects={};denom={}
 for o in objects:
  path=root/'inputs'/o['mask_file']
  with np.load(path) as d:
   sh=tuple(map(int,d['shape']));xy=list(map(int,d['xy']));mask=np.unpackbits(d['packed'],count=np.prod(sh)).reshape(sh).astype(bool)
  yy,xx=np.nonzero(mask);a,b,c,d=int(xx.min()),int(yy.min()),int(xx.max()+1),int(yy.max()+1)
  whole[o['id']]=mask[b:d,a:c];rects[o['id']]=[xy[0]+a,xy[1]+b,xy[0]+c,xy[1]+d];denom[o['id']]=int(mask.sum())
 train=[o['id'] for o in objects if o['reason']=='eligible' and o['split']=='train'];assert len(train)==163
 data=root/'dataset'
 if (data/'crop_records.jsonl').exists():raise ValueError('Refuse overwriting an existing prepared dataset')
 for d in ['images500','raw500','science_masks500','loss_masks500','source_valid500','targets500','labels_yolo_polygons500']:(data/d).mkdir(exist_ok=True)
 records=[];audit=[];seen={};shape_cut_ids=[]
 for count,i in enumerate(train):
  candidates,want=choose_candidates(polys[i],rects[i],i);row=dict(id=i,source_id=obj[i]['source_id'],full_source_polygon_area=polys[i].area,full_source_raster_pixels=denom[i],native_bbox_pixels=[rects[i][2]-rects[i][0],rects[i][3]-rects[i][1]],larger_than_500=any(v>N for v in [rects[i][2]-rects[i][0],rects[i][3]-rects[i][1]]),candidate_origins_considered=len(candidates),rejections=Counter(),maximum_tested_visibility=0.,full_view_possible_by_size=all(rects[i][k+2]-rects[i][k]<=N for k in [0,1]))
  valid_candidates=[]
  for x,y in candidates:
   left,top=ox+x*mpp,oy-y*mpp;foot=box(left,top-N*mpp,left+N*mpp,top)
   # No foreign split content, including pixels which might be loss-masked.
   if left+.5*mpp<xmin or left+(N-.5)*mpp>=train_hi or y<math.floor((oy-ymax)/mpp) or y+N-1>math.floor((oy-ymin)/mpp):row['rejections']['not_fully_train_owned_AOI']+=1;continue
   if not coverage.covers(foot):row['rejections']['source_coverage_unavailable']+=1;continue
   if lda.intersects(foot):row['rejections']['LDA_intersection']+=1;continue
   geom_fraction=polys[i].intersection(foot).area/polys[i].area
   g=clip_raster(whole[i],rects[i],(x,y));frac=int(g.sum())/denom[i];row['maximum_tested_visibility']=max(row['maximum_tested_visibility'],min(frac,geom_fraction))
   if frac<.5 or geom_fraction<.5:row['rejections']['below_50_percent_full_source']+=1;continue
   nearby=[j for j in obj if rects[j][0]<x+N and rects[j][2]>x and rects[j][1]<y+N and rects[j][3]>y]
   # Reject known ineligible / sub-half catalog objects into the loss-ignore map.
   geoms={j:clip_raster(whole[j],rects[j],(x,y)) for j in nearby};accepted={j for j,m in geoms.items() if obj[j]['reason']=='eligible' and obj[j]['split']=='train' and 2*int(m.sum())>=denom[j] and polys[j].intersection(foot).area>=.5*polys[j].area}
   for iteration in range(len(nearby)+1):
    valid=np.ones((N,N),bool)
    for j,g2 in geoms.items():
     if j not in accepted:valid[g2]=False
    remaining={j for j in accepted if 2*int((geoms[j]&valid).sum())>=denom[j]}
    if remaining==accepted:break
    accepted=remaining
   if i not in accepted:row['rejections']['focal_below_half_after_known_object_ignore']+=1;continue
   ignore_union=unary_union([polys[j] for j in nearby if j not in accepted])
   # Enforce both continuous-source area and common-grid raster area.
   gf={j:polys[j].intersection(foot).difference(ignore_union).area/polys[j].area for j in accepted}
   if any(f<.5-1e-12 for f in gf.values()):row['rejections']['continuous_area_below_half_after_ignore']+=1;continue
   full=int((g&valid).sum())==denom[i] and geom_fraction>=1-1e-12
   partial_count=sum(int((geoms[j]&valid).sum())<denom[j] for j in accepted)
   lost_fraction=sum(1-int((geoms[j]&valid).sum())/denom[j] for j in accepted)
   score=(int(not full),int((~valid).sum()),partial_count,lost_fraction,(x-want[0])**2+(y-want[1])**2)
   valid_candidates.append((score,(x,y),foot,geoms,sorted(accepted),valid,gf,geom_fraction))
  valid_candidates.sort(key=lambda x:x[0]);chosen=None
  for cand in valid_candidates:
   raw,source_valid,reads=source.read(cand[1])
   if not source_valid.all():row['rejections']['source_NoData_pixels']+=1;continue
   chosen=(*cand,raw,source_valid,reads);break
  row['rejections']=dict(row['rejections']);row['geometrically_suitable_candidates']=len(valid_candidates)
  if chosen is None:
   row['status']='exception_no_qualifying_full_valid_native500_window';audit.append(row);print('EXCEPTION',i,row['rejections'],flush=True);continue
  score,w,foot,geoms,ids,valid,gf,geom_fraction,raw,source_valid,reads=chosen
  x,y=w;science=np.ones((N,N),bool)
  masks=np.stack([geoms[j]&valid for j in ids]);bbs=boxes(masks)
  signature=tuple(w)
  near=None
  for old_index,old in enumerate(records):
   ix=max(0,N-abs(x-old['native_origin'][0]));iy=max(0,N-abs(y-old['native_origin'][1]));inter=ix*iy
   same=set(ids)==set(old['instance_ids'])
   almost_complete=all(d['visible_fraction']>=.99 for d in old['objects'] if d['retained'])
   if same and almost_complete and inter/(2*N*N-inter)>.9:
    near=old_index;break
  if near is not None:
   records[near]['focal_ids'].append(i);row.update(status='near_duplicate_cluster_merged',crop_id=records[near]['crop_id'],reason='same annotated identities, >90% window IoU, every source footprint already >=99% visible');audit.append(row);continue
  if signature in seen:
   records[seen[signature]]['focal_ids'].append(i);row.update(status='covered_by_existing_identical_window',crop_id=records[seen[signature]]['crop_id']);audit.append(row);continue
  name=f'native500_{len(records):04d}_C{i:03d}';seen[signature]=len(records)
  rgb=np.repeat(np.rint(np.clip((raw.astype('float32')-meta['contrast'][0])/(meta['contrast'][1]-meta['contrast'][0]),0,1)*255).astype('uint8')[...,None],3,axis=2)
  # Retain unaltered normalized imagery on disk; the loader applies ignore fill.
  paths={key:folder+'/'+name+ext for key,folder,ext in [('image','images500','.png'),('raw','raw500','.tif'),('science_mask','science_masks500','.png'),('mask','loss_masks500','.png'),('source_valid','source_valid500','.png'),('instance_file','targets500','.npz'),('yolo_polygon_label','labels_yolo_polygons500','.txt')]}
  tf=from_origin(ox+x*mpp,oy-y*mpp,mpp,mpp)
  with rasterio.open(data/paths['raw'],'w',driver='GTiff',width=N,height=N,count=1,dtype=raw.dtype,transform=tf,crs=source.sources[0][2].crs,compress='deflate') as dst:dst.write(raw,1)
  Image.fromarray(rgb).save(data/paths['image'])
  for key,a in [('science_mask',science),('mask',valid),('source_valid',source_valid)]:Image.fromarray(a.astype('uint8')*255).save(data/paths[key])
  np.savez_compressed(data/paths['instance_file'],shape=np.array([N,N],np.int32),ids=np.array(ids,np.int64),masks=np.packbits(masks.reshape(len(ids),-1),axis=1),bboxes=bbs)
  # Visualization/interchange polygons are geometrically clipped source footprints;
  # the exact packed masks, with all exclusions applied, are the training authority.
  lines=[]
  for j in ids:
   p=polys[j].intersection(foot).difference(unary_union([polys[k] for k in geoms if k not in ids]))
   parts=[p] if p.geom_type=='Polygon' else [q for q in getattr(p,'geoms',[]) if q.geom_type=='Polygon']
   for q in parts:
    coords=np.asarray(q.exterior.coords)[:-1];px=(coords[:,0]-(ox+x*mpp))/mpp/N;py=((oy-y*mpp)-coords[:,1])/mpp/N
    lines.append('0 '+' '.join(f'{v:.9f}' for v in np.column_stack([px,py]).clip(0,1).reshape(-1)))
  (data/paths['yolo_polygon_label']).write_text('\n'.join(lines)+'\n')
  details=[]
  for j,g in geoms.items():
   if not g.any():continue
   visible=int((g&valid).sum());fraction=visible/denom[j]
   cut=int(visible<denom[j] and (np.any(g[0]) or np.any(g[-1]) or np.any(g[:,0]) or np.any(g[:,-1])))
   details.append(dict(id=j,source_id=obj[j]['source_id'],retained=j in ids,full_source_pixels=denom[j],visible_valid_pixels=visible,visible_fraction=fraction,continuous_visible_area_fraction=gf.get(j,0),full_source_area=polys[j].area,fully_visible=visible==denom[j],native_window_edge_cut=bool(cut),source_bbox_pixels=[rects[j][2]-rects[j][0],rects[j][3]-rects[j][1]],reason='retained_full_source_half_rule' if j in ids else 'known_object_ignore_below_half_or_ineligible'))
  rec=dict(crop_id=name,focal_ids=[i],instance_ids=ids,split='train',native_origin=[x,y],native_window=[x,y,N,N],world_bounds=list(foot.bounds),pixel_size_m=mpp,content_size=500,network_size=512,resize_factor=1.,padding=[6,6,6,6],sources=reads,objects=details,**paths,geographic_train_pixels=N*N,foreign_split_content_pixels=0,source_NoData_pixels=0,science_excluded_pixels=0,known_object_ignored_pixels=int((~valid).sum()),padding_fraction=1-N*N/SIZE**2,network_invalid_fraction=1-float(valid.sum())/SIZE**2,context_fraction=1-float(np.any(masks,axis=0).sum())/(N*N),visible_full_source_rule='both continuous polygon area and common-grid raster area >=0.5')
  records.append(rec);row.update(status='retained',crop_id=name,native_origin=list(w),retained_focal_fraction=next(d['visible_fraction'] for d in details if d['id']==i));audit.append(row)
  if (count+1)%20==0:print(f'Prepared {count+1}/163 IDs, {len(records)} windows',flush=True)
 (data/'crop_records.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records));(root/'reports/catalog_window_audit.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in audit))
 represented=sorted({j for r in records for j in r['instance_ids']});details=[dict(crop_id=r['crop_id'],**d) for r in records for d in r['objects'] if d['retained']]
 full=sum(d['fully_visible'] for d in details);partial=[d for d in details if not d['fully_visible']]
 summary=dict(status='dataset_prepared_no_training',native_content_pixels=500,network_pixels=512,resize_factor=1.,images=len(records),requested_train_ids=163,represented_train_ids=len(represented),represented_ids=represented,exceptions=[a for a in audit if a['status'].startswith('exception')],instance_appearances=len(details),full_appearances=full,partial_appearances=len(partial),minimum_raster_visibility=min(d['visible_fraction'] for d in details),minimum_continuous_visibility=min(d['continuous_visible_area_fraction'] for d in details),appearances_per_id=dict(Counter(str(d['id']) for d in details)),source_NoData_pixels=0,LDA_pixels_in_training_images=0,foreign_split_content_pixels=0,original_parent_PNGs_read_for_preparation=0,artificial_parent_boundary_cuts=0,remaining_native_window_boundary_cuts=sum(d['native_window_edge_cut'] for d in details),partial_details=partial,padding_pixels_per_image=SIZE*SIZE-N*N,padding_percent=100*(1-N*N/SIZE**2),known_object_ignore_pixels=sum(r['known_object_ignored_pixels'] for r in records),original_validation_records=697,original_validation_ids=44,training_launched=False,optimizer_updates=0,quality_policy='500 content pixels all finite, inside frozen train ownership/AOI and outside LDA; known incomplete/ineligible objects ignored; fully visible focal preferred, one chosen window per focal ID; prioritize complete targets then minimize incidental clipping; merge >90% overlapping same-ID windows only when all existing footprints >=99% visible',low_area_cutoff_applied=False,diameter_cutoff_applied=False,annotations_certified_complete=False,fully_valid_window_search='17 positions per axis plus preference and center/endpoints; rejected IDs require exhaustive check before impossibility claims')
 dump(root/'reports/DATASET_AUDIT.json',summary);dump(root/'reports/INSTANCE_APPEARANCES.json',details)
 dump(root/'PREPARATION_STATUS.json',dict(status='dataset_prepared_audit_pending',images=len(records),training_authorized=False,training_launched=False,optimizer_updates=0))
 print(json.dumps({k:summary[k] for k in ['images','represented_train_ids','instance_appearances','full_appearances','partial_appearances','minimum_raster_visibility','remaining_native_window_boundary_cuts']},indent=2),flush=True)

if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);ap.add_argument('--sources',type=Path,required=True);a=ap.parse_args();prepare(a.root,json.loads(a.sources.read_text()))
