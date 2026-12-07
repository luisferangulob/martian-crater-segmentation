"""Build and audit a native-scale, spatially blocked one-class glacier dataset."""
import hashlib,json,math,sys
from pathlib import Path
import numpy as np
from osgeo import ogr,osr
from gis_windows import *

root=Path(sys.argv[1]);out=root/'on_glacier_craters';out.mkdir(exist_ok=False);data=out/'dataset';data.mkdir()
src=Sources(root)
vectors=ogr.Open(str(root/'reports/source_geometry_audit.gpkg'));ldas={}
for _,g,r in features(vectors,'preliminary_units_v2_d'):
    name=r['properties']['Area_Name']
    if name.startswith('LDA '):ldas[name]=g
left=union_all([ldas['LDA 1'],ldas['LDA 2']]);right=ldas['LDA 3'];assert not left.Intersects(right)
targets=features(vectors,'test1oct_CRATER');assert len(targets)==86
assert len({g.ExportToWkb().hex() for _,g,_ in targets})==86
assert all(g.Intersection(left).GetArea()/g.GetArea()>0.99999 for _,g,_ in targets)
SIDE=192; CONTEXT=10; GAP=192
# Center focal bounds on an actual stride-8 anchor, four pixels from the image
# center. This integer-only translation preserves native pixels and masks.
wins={}
for fid,g,_ in targets:
    x,y,w,h=centered(g,SIDE)
    wins[fid]=(x+4,y+4,w,h)
# Explicit held-out block on one edge. Choose using geometry/size balance only;
# prohibit overlap of complete image crops (not merely supervised areas).
diam={i:r['area_eq_diameter_at_5m_px'] for i,g,r in targets};median=float(np.median(list(diam.values())))
options=[]
for axis in (0,1):
    for direction in (1,-1):
        ordered=sorted(targets,key=lambda it:direction*wins[it[0]][axis])
        for n in range(16,26):
            val={i for i,g,r in ordered[:n]}
            bound=max(direction*wins[i][axis]+(SIDE if direction==1 else 0) for i in val)
            train={i for i,g,r in ordered[n:] if direction*wins[i][axis]-(SIDE if direction==-1 else 0)>=bound+GAP}
            cut=set(wins)-val-train
            if len(train)<45:continue
            # Exclude labeling of any ID whose geometry touches an opposite crop.
            if any(g.Intersects(tile_poly(wins[j])) for i,g,r in targets for j in (train if i in val else val if i in train else []) ):continue
            sizebalance=abs(sum(diam[i]<=median for i in val)/len(val)-.5)
            options.append(((len(cut),sizebalance,abs(n-20),axis,direction),train,val,cut,bound))
assert options,'No safe geographic block retaining 45+ training and 16+ validation IDs'
score,train,val,cut,bound=min(options,key=lambda x:x[0]);axis,direction=score[-2:]
assert not train&val and not (train|val)&cut
for i in train:
    for j in val:assert tile_poly(wins[i]).Distance(tile_poly(wins[j]))>=GAP*PX-1e-5
target_map={i:g for i,g,_ in targets}
neighborhood={i:g.Buffer(CONTEXT*PX,8) for i,g,_ in targets}
records=[]
for fid,_,_ in targets:
    if fid in cut:continue
    selected=train if fid in train else val;split='train' if fid in train else 'val'
    win=wins[fid];box=tile_poly(win);img,valid,source=src.read(win);domain=rasterize([left],win,src.crs)
    if not valid.all():raise RuntimeError(f'Incomplete native image support for left-glacier crop {fid}: {valid.mean():.4f}')
    ids=[];masks=[];supervision=np.zeros(valid.shape,bool);seen=np.zeros(valid.shape,bool)
    for i,g,_ in targets:
        if not g.Intersects(box):continue
        m=rasterize([g],win,src.crs)
        if not m.any():continue
        if i in selected:
            ids.append(i);masks.append(m)
            supervision|=rasterize([neighborhood[i]],win,src.crs)
        else:
            seen|=rasterize([neighborhood[i]],win,src.crs)
    supervised=valid&domain&supervision&~seen
    if np.any(np.asarray(masks)&~supervised):
        # Positives win over excluded unselected *neighborhood*, but geometry may
        # never overlap a guard object's actual footprint.
        excluded=[g for i,g,_ in targets if i not in selected and g.Intersects(box)]
        foreign=rasterize(excluded,win,src.crs);positive=np.any(masks,axis=0)
        assert not (positive&foreign).any() and not (positive&~(valid&domain)).any()
        supervised|=positive
    assert fid in ids and supervised.any() and all(not (m&~supervised).any() for m in masks)
    assert not any(g.Intersects(box) for g in [right])
    checks=[]
    for i,m in zip(ids,masks):
        y,x=np.nonzero(m)
        whole=rasterize([target_map[i]],centered(target_map[i],SIDE),src.crs)
        if m.sum()!=whole.sum(): # cut fragments are masked from supervision, never used as clipped training shapes
            assert i!=fid
            supervised &= ~rasterize([neighborhood[i]],win,src.crs)
            continue
        # Ensure strict interior stride-8 anchor is available to the installed TAL matcher.
        cy,cx=np.mgrid[4:SIDE:8,4:SIDE:8];eligible=((cx>x.min())&(cx<x.max()+1)&(cy>y.min())&(cy<y.max()+1))
        count=int((eligible&supervised[cy,cx]).sum())
        if not count:
            assert i!=fid,(fid,i)
            supervised &= ~rasterize([neighborhood[i]],win,src.crs)
            continue
        checks.append((i,m,count))
    true_ids=[i for i,m,n in checks];masks=np.array([m for i,m,n in checks])
    assert fid in true_ids and not (masks&~supervised[None]).any()
    p=data/f'{split}_{fid:03d}.npz';np.savez_compressed(p,img=normalize(img),science=valid&domain,valid=supervised,masks=masks,ids=np.asarray(true_ids,np.int64))
    records.append(dict(fid=fid,split=split,window=win,ids=true_ids,source=source,low_level_anchor_candidates={i:n for i,_,n in checks},annotated_mask_pixels={i:int(m.sum()) for i,m,_ in checks},loss_valid_pixels=int(supervised.sum()),left_domain_pixels=int((valid&domain).sum()),real_context_no_padding=True,file=p.name,sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
assert len({r['sha256'] for r in records})==len(records)
# Materialize native right-glacier coverage and domain at original coordinate grid.
# Keep imagery unchanged, separate the inference validity mask, and retain the west
# and east source provenance. No right-glacier input statistics are used.
regions={}
for label,domain in [('left_diagnostic',left),('right_inference',right)]:
    l,t,r,b=indices(domain);border=192;win=(l-border,t-border,r-l+2*border,b-t+2*border)
    im,valid,sources=src.read(win);ds=rasterize([domain],win,src.crs);good=valid&ds
    p=out/(label+'_native.npz');np.savez_compressed(p,img=im,domain=good)
    regions[label]=dict(window=win,path=p.name,domain_pixels=int(ds.sum()),source_valid_domain_pixels=int(good.sum()),coverage=float(good.sum()/ds.sum()),source=sources)
    del im,valid,ds,good
manifest=dict(status='passed',method='192 × 192 native 5 projected m/px. Supervision uses center-rasterized exact source polygons and a 10-native-pixel neighborhood inside LDA 1 or LDA 2. Unannotated areas beyond those neighborhoods contribute no background loss. Raw imagery context stays intact inside each input. No resizing, padding or fabricated negatives.',source_mapping='86 source polygons; LDA 1 and LDA 2 both contain annotations and share the western study complex; region held out from training is LDA 3',original_project_data_modified=False,shape=SIDE,context_native_pixels=CONTEXT,split_axis=('x','y')[axis],split_direction=direction,no_crop_geographic_overlap=True,buffer_native_pixels=GAP,train_ids=sorted(train),val_ids=sorted(val),guard_ids=sorted(cut),records=records,regions=regions,source_crs=src.crs,grid_origin=[X0,Y0],native_projected_m_per_pixel=PX,source_diameter_eq_px=diam,minimum_valid_stride8_anchors=min(v for r in records for v in r['low_level_anchor_candidates'].values()))
(out/'DATASET_AUDIT.json').write_text(json.dumps(manifest,indent=2)+'\n')
print({k:v for k,v in manifest.items() if k in ('train_ids','val_ids','guard_ids','regions','minimum_valid_stride8_anchors')},flush=True)
