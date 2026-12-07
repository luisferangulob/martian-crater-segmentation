"""A: keep exact native targets and use one common 8:1 scale for all net inputs."""
import hashlib,json,math,sys
from pathlib import Path
import numpy as np
from osgeo import gdal,ogr,osr
from gis_windows import *

root=Path(sys.argv[1]);out=root/'preliminary_impacts';out.mkdir(exist_ok=False);data=out/'dataset';data.mkdir()
src=Sources(root);vectors=ogr.Open(str(root/'reports/source_geometry_audit.gpkg'))
impacts=features(vectors,'preliminary_impacts')
impacts_complete=[(i,g,p) for i,g,p in impacts if not p['touches_map_extent_north_edge']]
assert len(impacts_complete)==6 and len(impacts)==8
units=features(vectors,'preliminary_units_v2_d')
ldas=union_all([g for _,g,p in units if p['properties']['Area_Name'].startswith('LDA ')])
domain=union_all([g for _,g,p in units])
assert all(g.Intersection(domain).GetArea()/g.GetArea()>.9999 for i,g,p in impacts_complete)
assert all(g.Intersection(ldas).GetDimension()<2 or g.Intersection(ldas).GetArea()<1e-6 for i,g,p in impacts_complete)
native_side=4096;n=512;factor=native_side//n
fids=[i for i,_,_ in impacts_complete];shapes={i:g for i,g,_ in impacts}; crop={}
for fid,g,p in impacts_complete:
    x,y,w,h=centered(g,native_side);x=factor*round(x/factor);y=factor*round(y/factor)
    # A preregistered deterministic offset spreads intact objects around input.
    dx,dy=[(-192,160),(160,-200),(-192,-160),(192,160),(0,256),(168,-160)][fid]
    test=[(dx,dy),(0,0),(0,512),(0,-512),(512,0),(-512,0),(0,1024)]
    best=None
    for a,b in test:
        win=(x+a,y+b,w,h);R=tile_poly(win)
        if not R.Contains(g.Buffer(256*PX)):continue
        im,v,sources=src.read(win)
        if v.all():best=win,im,v,sources;break
    if best is None:raise RuntimeError(f'Impact {fid}: no fully covered original 4096 window with 256 native pixels of context')
    win,im,v,sources=best;R=tile_poly(win);x,y,*_=win
    assert v.all() and x%8==y%8==0
    target=rasterize([g],win,src.crs)
    supervised=(rasterize([g.Buffer(256*PX)],win,src.crs)&rasterize([domain],win,src.crs)&~rasterize([ldas],win,src.crs))
    for j,h in shapes.items():
        if j!=fid and h.Intersects(R):supervised&=~rasterize([h.Buffer(256*PX)],win,src.crs)
    assert not (target&~supervised).any()
    science=rasterize([domain],win,src.crs)&~rasterize([ldas],win,src.crs)
    masked=supervised.reshape(n,8,n,8)
    # Exact center-rasterization at 5m is authoritative. Model target samples
    # that grid at the 40m cell center and a valid block needs real pixels and
    # exploratory support. Positive cells stay valid by definition.
    m=target[4::8,4::8].copy()
    valid=masked.all(axis=(1,3))|m
    reduced=np.rint(im.reshape(n,8,n,8).mean(axis=(1,3))).astype(np.uint8)
    ref=m.repeat(8,axis=0).repeat(8,axis=1)
    iou=float((ref&target).sum()/(ref|target).sum());assert iou>.95 and m.any()
    Y,X=np.nonzero(m);aa=np.mgrid[4:n:8,4:n:8];assert (valid[aa[0],aa[1]]&(aa[0]>Y.min())&(aa[0]<Y.max()+1)&(aa[1]>X.min())&(aa[1]<X.max()+1)).any()
    pth=data/f'fid{fid}_native_and_network.npz';np.savez_compressed(pth,native_image=im,native_exact_target=target,native_loss_domain=supervised,img=normalize(reduced),mask=m,valid=valid,science=science[4::8,4::8])
    crop[fid]=dict(fid=fid,window=win,primary_class='preliminary_impacts',file=pth.name,sha256=hashlib.sha256(pth.read_bytes()).hexdigest(),sources=sources,exact_native_area_px=int(target.sum()),net_target_area_px=int(m.sum()),native_coarse_mask_agreement_IoU=iou,context_native_pixels_at_least=256,input_padding_pixels=0,discrete_scale_factor=8,projected_window_width_m=native_side*PX,ignore_other_annotated_features=True)
folds=[]
for i in fids:
    # Fixed context guard around both object and complete held-out image.
    hold=tile_poly(crop[i]['window']).Buffer(512*PX);excluded=[j for j in fids if j!=i and tile_poly(crop[j]['window']).Intersects(hold)]
    train=[j for j in fids if j!=i and j not in excluded];assert len(train)>=3
    folds.append(dict(held_out=i,train=train,spatial_overlap_excluded=excluded,buffer_native_pixels=512,checkpoint_selection_used_held_out=False))
# Remaining geologic footprint, all LDAs out, both known complete/partial polygons
# (plus 256 px) removed from novel candidate claims; fixed 40m lattice across seams.
search_domain=domain.Difference(ldas).Difference(union_all([g.Buffer(256*PX) for _,g,_ in impacts]))
l,t,r,b=indices(search_domain)
startx=l//8*8;starty=t//8*8
step=3072
def tiled(a,b):
    return list(range(a,b,step))
inf=out/'inference_windows';inf.mkdir();required=[]
for y in tiled(starty,b):
    for x in tiled(startx,r):
        win=(x,y,native_side,native_side);geo=tile_poly(win)
        if not geo.Intersects(search_domain):continue
        domain_mask=rasterize([search_domain],win,src.crs)
        if not domain_mask.any():continue
        im,valid,sources=src.read(win)
        v=(valid&domain_mask)[4::8,4::8]
        if not v.any():continue
        sums=im.reshape(n,8,n,8).sum(axis=(1,3));counts=valid.reshape(n,8,n,8).sum(axis=(1,3))
        rgb=normalize(np.rint(sums/np.maximum(1,counts)).astype(np.uint8));rgb[counts==0]=114
        name=f'x{x}_y{y}.npz';np.savez_compressed(inf/name,img=rgb,valid=v)
        required.append(dict(window=win,file=name,native_domain_pixels=int(domain_mask.sum()),valid_native_domain_pixels=int((valid&domain_mask).sum()),model_valid_cells=int(v.sum()),sources=sources))
assert required
report=dict(status='passed',records=list(crop.values()),independent_annotated_objects=6,ignored_north_edge_feature_ids=[i for i,g,p in impacts if p['touches_map_extent_north_edge']],native_shape=[native_side,native_side],native_projected_m_per_pixel=PX,model_input_shape=[n,n],model_projected_m_per_pixel=PX*8,training_scale='Whole native crops retained, one fixed 8:1 downsample for every training and inference window; area average imagery, center-sampled exact masks; no object-wise zoom. Predictions have approximately 40 projected m grid resolution.',class_meaning='Irregular off-glacier area associated with large impacts; not small craters or traced rims.',inference_region_definition='Union of verified supplied geologic-unit footprints, excluding all LDAs and all 8 mapped impacts buffered by 256 native pixels. GDAL coverage only; source gaps are not searched. No QGIS project file was provided.',source_crs=src.crs,grid_origin=[X0,Y0],folds=folds,inference_windows=required)
(out/'DATASET_AUDIT.json').write_text(json.dumps(report,indent=2)+'\n')
print(str(dict(folds=folds,inference_windows=len(required),min_agreement=min(c['native_coarse_mask_agreement_IoU'] for c in crop.values()))),flush=True)
