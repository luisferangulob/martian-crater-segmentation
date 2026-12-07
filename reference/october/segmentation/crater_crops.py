"""Derived tight crops of preserved whole source footprints; no model imports."""
import argparse
from collections import Counter
import hashlib,json,math
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw


def read(path):return json.loads(Path(path).read_text())
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def dump(path,obj):Path(path).write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
def qualifies(numerator,denominator):return denominator>0 and 2*int(numerator)>=int(denominator)


def overlap(a,b):
    x,y=max(a[0],b[0]),max(a[1],b[1]);r,t=min(a[2],b[2]),min(a[3],b[3])
    if x>=r or y>=t:return None
    return (slice(y-a[1],t-a[1]),slice(x-a[0],r-a[0])),(slice(y-b[1],t-b[1]),slice(x-b[0],r-b[0]))


def extract(array,source_box,target_box,fill=0):
    out=np.full((target_box[3]-target_box[1],target_box[2]-target_box[0],*array.shape[2:]),fill,dtype=array.dtype)
    slices=overlap(target_box,source_box)
    if slices is not None:out[slices[0]]=array[slices[1]]
    return out


def native_window(obj,origin,mpp):
    left,bottom,right,top=obj['bounds'];width=(right-left)/mpp;height=(top-bottom)/mpp
    side=max(1,math.ceil(1.2*max(width,height)))
    cx=((left+right)/2-origin[0])/mpp;cy=(origin[1]-(bottom+top)/2)/mpp
    x=math.floor(cx-side/2);y=math.floor(cy-side/2)
    return [x,y,x+side,y+side]


def settle(geometries,base_valid,objects,denominators):
    """Monotone removal: every rejected known object becomes an ignore region."""
    accepted={i for i,m in geometries.items() if objects[i]['reason']=='eligible' and objects[i]['split']=='train'
              and qualifies(np.count_nonzero(m&base_valid),denominators[i])}
    rounds=0
    while True:
        valid=base_valid.copy()
        for i,m in geometries.items():
            if i not in accepted:valid[m]=False
        remaining={i for i in accepted if qualifies(np.count_nonzero(geometries[i]&valid),denominators[i])}
        rounds+=1
        if remaining==accepted:return sorted(accepted),valid,rounds
        accepted=remaining
        if rounds>len(geometries)+1:raise RuntimeError('Visibility/ignore policy failed to converge')


def output_array(array,binary=False):
    mode=Image.Resampling.NEAREST if binary else Image.Resampling.BILINEAR
    resized=np.asarray(Image.fromarray(array.astype('uint8')*(255 if binary else 1)).resize((500,500),mode))
    if binary:resized=resized>0
    pads=((6,6),(6,6))+(((0,0),) if resized.ndim==3 else ())
    return np.pad(resized,pads,constant_values=False if binary else 114)


def boxes(masks):
    result=[]
    for mask in masks:
        y,x=np.nonzero(mask)
        if not len(x):raise ValueError('A retained native positive vanished during resampling')
        x1,x2,y1,y2=int(x.min()),int(x.max()+1),int(y.min()),int(y.max()+1)
        result.append([(x1+x2)/1024,(y1+y2)/1024,(x2-x1)/512,(y2-y1)/512])
    return np.array(result,dtype='float32').reshape(-1,4)


def prepare(cfg):
    run=Path(cfg['experiment']);out=Path(cfg['crop_dataset']);out.mkdir(parents=True,exist_ok=False)
    data=Path(cfg['dataset']);prepared=Path(cfg['prepared'])
    selected=read(cfg['training_selection_manifest'])
    if sha(cfg['training_selection_manifest'])!=cfg['training_selection_manifest_sha256']:raise ValueError('Model-3 selection identity differs')
    if selected['selected_train_records']!=396:raise ValueError('Wrong parent subset')
    old_records=[json.loads(s) for s in (prepared/'segmentation_records.jsonl').read_text().splitlines() if s.strip()]
    if sha(prepared/'segmentation_records.jsonl')!=selected['polygon_records_sha256']:raise ValueError('Source polygon records changed')
    by_record={(r['tile_id'],r['split']):r for r in old_records};objects=read(prepared/'segmentation_objects.json')
    obj={o['id']:o for o in objects};meta=read(data/'project.json');origin=meta['config']['grid_origin'];mpp=meta['summary']['output_m_per_pixel']
    source_manifest=read(data/'integrity_manifest.json')['sha256_by_archive_path'];target_manifest=read(prepared/'segmentation_target_manifest.json')['sha256_by_path']
    def source_check(name):
        matches=[v for k,v in source_manifest.items() if k==name or k.endswith('/'+name)]
        if len(matches)!=1:raise ValueError('Ambiguous original source manifest entry: '+name)
        if sha(data/name)!=matches[0]:raise ValueError('Original source hash differs: '+name)
    whole={};rects={};denom={};source_hashes={}
    for o in objects:
        path=prepared/o['mask_file']
        if sha(path)!=target_manifest[o['mask_file']]:raise ValueError('Whole polygon source changed')
        with np.load(path,allow_pickle=False) as d:
            shape=tuple(map(int,d['shape']));xy=list(map(int,d['xy']))
            whole[o['id']]=np.unpackbits(d['packed'],count=int(np.prod(shape))).reshape(shape).astype(bool)
        rects[o['id']]=[xy[0],xy[1],xy[0]+shape[1],xy[1]+shape[0]];denom[o['id']]=int(whole[o['id']].sum())
        source_hashes[o['mask_file']]=sha(path)
    for name in ('images','loss_masks','science_masks','targets','previews'):(out/name).mkdir()
    accepted=[];candidates=[];seen={};different_parent_raster_pixels=0;old_instances=0
    for pnum,parent in enumerate(selected['selected_records']):
        r=by_record[(parent['tile_id'],'train')]
        for name in (r['image'],r['mask'],'science_masks/'+r['tile_id']+'.png'):source_check(name)
        if sha(prepared/r['instance_file'])!=target_manifest[r['instance_file']]:raise ValueError('Stored parent targets differ')
        image=np.asarray(Image.open(data/r['image']).convert('RGB')).copy()
        science=np.asarray(Image.open(data/'science_masks'/(r['tile_id']+'.png')))>0
        base=np.asarray(Image.open(data/r['mask']))>0
        if image.shape!=(640,640,3) or np.any(base&~science):raise ValueError('Original image/mask mismatch')
        parent_box=[r['col']*480,r['row']*480,r['col']*480+640,r['row']*480+640]
        with np.load(prepared/r['instance_file'],allow_pickle=False) as t:
            original_masks=np.unpackbits(t['masks'],axis=1,count=640*640).reshape(-1,640,640).astype(bool)
            if t['ids'].tolist()!=parent['instance_ids']:raise ValueError('Parent ID order mismatch')
        for identity,old in zip(parent['instance_ids'],original_masks):
            parent_geom=extract(whole[identity],rects[identity],parent_box)&base
            different_parent_raster_pixels+=int(np.count_nonzero(parent_geom^old));old_instances+=1
        for focal in parent['instance_ids']:
            window=native_window(obj[focal],origin,mpp);side=window[2]-window[0]
            native=extract(image,parent_box,window,114);v=extract(base,parent_box,window);s=extract(science,parent_box,window)
            available=extract(np.ones((640,640),bool),parent_box,window)
            geoms={i:extract(whole[i],rects[i],window) for i in obj if overlap(rects[i],window) is not None and overlap(rects[i],parent_box) is not None}
            ids,valid,rounds=settle(geoms,v,obj,denom)
            details=[]
            for i,g in geoms.items():
                pixels=int((g&valid).sum());visible_available=int((g&available).sum())
                if not visible_available and i!=focal:continue
                details.append(dict(id=i,source_id=obj[i]['source_id'],source_row_index=obj[i]['source_row_index'],
                    source_geometry_sha256=obj[i]['source_geometry_sha256'],source_split=obj[i]['split'],global_reason=obj[i]['reason'],
                    source_diameter_km=obj[i]['diam_km'],full_source_pixels=denom[i],available_footprint_pixels=visible_available,
                    original_valid_pixels=int((g&v).sum()),final_valid_pixels=pixels,visible_fraction=pixels/denom[i],
                    retained=i in ids,reason='retained_at_least_half' if i in ids else ('below_half_or_ignore_overlap' if obj[i]['reason']=='eligible' and obj[i]['split']=='train' else 'global_or_geographic_exclusion')))
            d_focal=next(d for d in details if d['id']==focal)
            candidate=dict(candidate_index=len(candidates),parent_tile_id=r['tile_id'],focal_id=focal,parent_image=r['image'],
                parent_instance_ids=parent['instance_ids'],source_window=window,parent_window=parent_box,native_side=side,
                native_parent_offset=[window[0]-parent_box[0],window[1]-parent_box[1]],resize_factor=500/side,
                content_size=500,tensor_size=512,padding=[6,6,6,6],mpp=mpp,source_origin=origin,
                native_available_pixels=int(available.sum()),native_usable_pixels=int(valid.sum()),
                focal_visibility=d_focal['visible_fraction'],objects=details,ignore_resolution_rounds=rounds)
            if focal not in ids:
                candidate['status']='rejected';candidate['reason']='focal_below_50_percent_after_exclusions';candidates.append(candidate);continue
            native[~valid]=114
            rgb=output_array(native);loss=output_array(valid,True);sci=output_array(s,True)
            masks=np.stack([output_array(geoms[i]&valid,True)&loss for i in ids])
            rgb[~loss]=114
            if np.any(masks&~loss[None]) or np.any(loss&~sci):raise ValueError('Transformed mask policy mismatch')
            if any(not qualifies(next(d['final_valid_pixels'] for d in details if d['id']==i),denom[i]) for i in ids):raise ValueError('Visibility invariant failed')
            signature=hashlib.sha256(json.dumps([window,ids],sort_keys=True).encode()+rgb.tobytes()+loss.tobytes()+sci.tobytes()+masks.tobytes()).hexdigest()
            provenance=dict(parent_tile_id=r['tile_id'],focal_id=focal,parent_image=r['image'])
            if signature in seen:
                target=accepted[seen[signature]];target['parent_provenance'].append(provenance)
                candidate.update(status='deduplicated',crop_id=target['crop_id']);candidates.append(candidate);continue
            crop_id=f'crop_{len(accepted):04d}_C{focal:03d}';seen[signature]=len(accepted)
            image_path='images/'+crop_id+'.png';loss_path='loss_masks/'+crop_id+'.png';science_path='science_masks/'+crop_id+'.png';target_path='targets/'+crop_id+'.npz'
            Image.fromarray(rgb).save(out/image_path);Image.fromarray(loss.astype('uint8')*255).save(out/loss_path);Image.fromarray(sci.astype('uint8')*255).save(out/science_path)
            np.savez_compressed(out/target_path,shape=np.array([512,512],dtype='int32'),ids=np.array(ids,dtype='int64'),
                masks=np.packbits(masks.reshape(len(ids),-1),axis=1),bboxes=boxes(masks))
            entry=dict(**candidate,crop_id=crop_id,split='train',image=image_path,mask=loss_path,science_mask=science_path,
                instance_file=target_path,instance_ids=ids,parent_provenance=[provenance],signature=signature,
                retained_objects=[d for d in details if d['retained']],ignored_objects=[d for d in details if not d['retained']],
                usable_loss_pixels=int(loss.sum()),usable_loss_fraction=float(loss.mean()),geographic_ownership='unchanged original training loss mask')
            accepted.append(entry);candidate.update(status='retained',crop_id=crop_id);candidates.append(candidate)
        if (pnum+1)%50==0:print(f'Crop preparation {pnum+1}/396 parents; {len(candidates)} candidates; {len(accepted)} unique crops',flush=True)
    if not accepted:raise ValueError('No qualifying tight crops')
    (out/'crop_records.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in accepted))
    (out/'candidate_audit.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in candidates))
    owned={i for r in accepted for i in r['instance_ids']};parent_ids=set(selected['selected_unique_crater_ids'])
    if not owned<=parent_ids:raise ValueError('Unexpected train identity added outside original ownership')
    fractions={i:max((d['visible_fraction'] for c in candidates for d in c['objects'] if d['id']==i),default=0.) for i in parent_ids}
    report=dict(status='prepared',parent_images=396,parent_instance_appearances=old_instances,candidate_crops=len(candidates),
        retained_unique_crops=len(accepted),candidate_status_counts=dict(Counter(c['status'] for c in candidates)),
        unique_retained_catalog_ids=len(owned),retained_catalog_ids=sorted(owned),unrepresented_training_ids=sorted(parent_ids-owned),
        unrepresented_objects=[dict(id=i,diam_km=obj[i]['diam_km'],larger_than_original_tile=obj[i]['larger_than_tile'],maximum_candidate_fraction=fractions[i]) for i in sorted(parent_ids-owned)],
        retained_instance_appearances=sum(len(r['instance_ids']) for r in accepted),
        full_vs_partial=dict(Counter('full' if d['visible_fraction']>=1-1e-12 else 'partial_at_least_half' for r in accepted for d in r['retained_objects'])),
        views_per_catalog_id=dict(Counter(str(i) for r in accepted for i in r['instance_ids'])),
        crop_policy='full-source-bbox-centered square, ceil(1.20 * maximum native side), floor start; bilinear resize500; nearest binary masks; ignored six-pixel padding to512',
        native_rasterization='unchanged baseline whole-source polygon rasters (all_touched=True on original global grid); common numerator/denominator grid',
        original_per_tile_target_xor_pixels_vs_whole_grid=different_parent_raster_pixels,
        rasterization_boundary_note='Existing per-tile targets clip polygon before rasterizing; derivative targets use preserved whole-grid raster for consistent full-area visibility. Original targets remain unchanged.',
        threshold=0.5,visibility_measured_before_resizing=True,low_area_cutoff_applied=False,size_cutoff_applied=False,
        validation_records_unchanged=697,validation_crater_denominator_unchanged=44,test_used_for_selection=False,
        annotations_complete=False,original_images_modified=False,new_annotations_created=False,
        source_geometry_sha256_by_path=source_hashes)
    dump(out/'PREPARATION_REPORT.json',report)
    previews(cfg,accepted,candidates,obj,whole,rects)
    manifest={str(p.relative_to(out)):dict(bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(out.rglob('*')) if p.is_file() and p.name!='INTEGRITY_MANIFEST.json'}
    dump(out/'INTEGRITY_MANIFEST.json',manifest)
    print(json.dumps({k:v for k,v in report.items() if k not in ('source_geometry_sha256_by_path','views_per_catalog_id','retained_catalog_ids')},indent=2),flush=True)


def outline(image,masks):
    a=np.asarray(image.convert('RGB')).copy()
    for m in masks:
        p=np.pad(m,1);inner=np.logical_and.reduce([p[y:y+m.shape[0],x:x+m.shape[1]] for y in range(3) for x in range(3)])
        a[m&~inner]=[20,255,60]
    return Image.fromarray(a)


def previews(cfg,records,candidates,obj,whole,rects):
    data=Path(cfg['dataset']);out=Path(cfg['crop_dataset']);choices=[]
    predicates=[lambda r:r['focal_id']==285,lambda r:r['focal_id']==248 and .5<=r['focal_visibility']<.9,
                lambda r:len(r['parent_instance_ids'])>1,lambda r:r['focal_visibility']<.65]
    for pred in predicates:
        match=next((r for r in records if pred(r) and r not in choices),None)
        if match:choices.append(match)
    rejected=next((r for r in candidates if r['status']=='rejected'),None)
    rows=[]
    for r in choices+([rejected] if rejected else []):
        original=Image.open(data/r['parent_image']).convert('RGB')
        parent=next(x for x in read(cfg['training_selection_manifest'])['selected_records'] if x['tile_id']==r['parent_tile_id'])
        valid=np.asarray(Image.open(data/parent['mask']))>0
        pm=[extract(whole[i],rects[i],r['parent_window'])&valid for i in r['parent_instance_ids']]
        left=outline(original,pm);left.thumbnail((500,500))
        if r.get('crop_id'):
            right=Image.open(out/'images'/(r['crop_id']+'.png')).convert('RGB')
            with np.load(out/'targets'/(r['crop_id']+'.npz')) as d:
                ms=np.unpackbits(d['masks'],axis=1,count=512*512).reshape(-1,512,512).astype(bool)
            right=outline(right,ms);right.thumbnail((500,500))
        else:
            right=Image.new('RGB',(500,500),'#333333');ImageDraw.Draw(right).text((20,200),'REJECTED: full-source visibility below 50%',fill='white')
        canvas=Image.new('RGB',(1020,555),'white');canvas.paste(left,(0,30));canvas.paste(right,(520,30));d=ImageDraw.Draw(canvas)
        d.text((5,5),'Original 640 tile + supplied outlines',fill='black');d.text((525,5),'Tight zoom + actual targets; ignored padding retained',fill='black')
        d.text((5,535),f"{r['parent_tile_id']} | focal C{r['focal_id']} | native visibility {r['focal_visibility']:.4%}",fill='black')
        filename=f"C{r['focal_id']}_{r['parent_tile_id']}.png";canvas.save(out/'previews'/filename);rows.append(canvas)
    sheet=Image.new('RGB',(1020,555*len(rows)),'white')
    for i,row in enumerate(rows):sheet.paste(row,(0,i*555))
    sheet.save(out/'previews/BEFORE_AFTER_CONTACT_SHEET.jpg',quality=94)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);a=ap.parse_args();prepare(read(a.config))
