"""Regular overlapping matrix; science masks and geographically disjoint split masks."""
from collections import Counter
from contextlib import ExitStack
from dataclasses import dataclass, asdict
import json
import csv
import hashlib
import math
from pathlib import Path
import random

import geopandas as gpd
import numpy as np
from PIL import Image, ImageDraw
import rasterio
from rasterio.enums import Resampling
from rasterio.features import rasterize
from rasterio.merge import merge
from rasterio.transform import from_origin
from shapely.geometry import box, mapping
from shapely.ops import unary_union
from shapely.strtree import STRtree

from mars_grid import GRID_CRS, inspect_rasters, to_numeric_grid
from review_preflight import write_review_templates


@dataclass
class MatrixConfig:
    base_dir: str = '/content/drive/MyDrive/EasternHellasTest1'
    rasters: tuple = ('MurrayLab_CTX_V01_E100_N-44_Mosaic.tif',
                      'MurrayLab_CTX_V01_E104_N-44_Mosaic.tif')
    crater_file: str = 'CRATER_EHellas_subregion1.shp'
    units_file: str = 'preliminary_units_v2_d.shp'
    output_dir: str = '/content/Crater_Matrix'
    image_size: int = 640
    overlap: float = .25
    downsample: int | None = None
    min_target_pixels: float = 20
    min_label_pixels: float = 1
    units_latitude_type: str = 'planetocentric'
    split_fractions: tuple = (.70,.15,.15)
    seed: int = 42
    fill_value: int = 114
    review_complete: bool = False
    source_id_field: str | None = None
    min_train_usable_fraction: float = .02
    grid_origin: tuple | None = None
    annotation_policy: str = 'review_required'
    annotation_use_note: str = ''


def json_value(value):
    if isinstance(value,np.generic):
        value=value.item()
    if value is None or isinstance(value,(str,bool,int)):
        return value
    if isinstance(value,float):
        return value if math.isfinite(value) else None
    return str(value)


def source_metadata(frame,id_field=None):
    """Keep local IDs for arrays; source identities survive row reordering.

    Geometry hashes are reproducible provisional identities, NOT a permanent
    scientific ID after a geometry edit. Prefer a maintained unique source field.
    """
    if id_field and id_field not in frame:
        raise ValueError(f'Source ID field not found: {id_field}')
    rows=[];seen=set()
    for position,(index,row) in enumerate(frame.iterrows()):
        attributes={k:json_value(v) for k,v in row.items() if k!=frame.geometry.name}
        digest=hashlib.sha256(row.geometry.normalize().wkb).hexdigest()
        if id_field:
            value=attributes[id_field]
            if value is None or str(value).strip()=='':
                raise ValueError('Source identity field has empty values.')
            identity=f'{id_field}:{value}'
        else:
            identity='geometry-sha256:'+digest
        if identity in seen:
            raise ValueError('Duplicate source identity; supply a maintained unique source_id_field.')
        seen.add(identity)
        diameter=attributes.get('Diam_km')
        try:
            diameter=float(diameter)
            if not math.isfinite(diameter) or diameter<=0:
                diameter=None
        except (TypeError,ValueError):
            diameter=None
        rows.append(dict(source_id=identity,source_row_index=json_value(index),
            source_geometry_sha256=digest,source_attributes=attributes,diam_km=diameter,
            source_geometry_was_valid=bool(row.geometry.is_valid),
            source_identity_kind='maintained_field' if id_field else 'provisional_geometry_hash'))
    return rows


def record_coverage(objects,records,attempts=None):
    """Own each represented object once; never define scientific truth by export success."""
    for r in records:
        r['eval_ids']=[]
    audit=[]
    for obj in objects:
        identity=obj['id']
        candidates=[r for r in records if identity in r['label_ids']]
        full=[r for r in candidates if identity in r['full_view_ids']]
        if obj['reason']=='eligible' and candidates:
            owner=min(candidates,key=lambda r:(identity not in r['full_view_ids'],
                identity not in r['center_visible_ids'],r['tile_id'],r['split']))
            owner['eval_ids'].append(identity)
            owner_id=owner['tile_id']
        else:
            owner_id=None
        status=('globally_excluded:'+obj['reason'] if obj['reason']!='eligible' else
                'eligible_not_labeled_in_export' if not candidates else
                'full_view_available' if full else 'fragment_only')
        audit.append(dict(id=identity,source_id=obj.get('source_id'),split=obj['split'],
            global_reason=obj['reason'],larger_than_tile=obj['larger_than_tile'],
            status=status,label_rows=len(candidates),full_view_records=len(full),
            partial_view_records=sum(identity in r['partial_tile_ids'] for r in candidates),
            training_candidate_records=sum(r.get('training_eligible',False) for r in candidates),
            ignored_records=sum(any(x['id']==identity for x in r.get('ignored_objects',[]))
                                for r in (attempts if attempts is not None else records)),
            evaluation_owner_tile=owner_id,
            owner_view='full' if full else 'fragment' if owner_id else None))
    return audit


def split_report(objects,records):
    result={}
    for split in ('train','val','test'):
        rows=[r for r in records if r['split']==split]
        ids={i for r in rows for i in r['label_ids']}
        full={i for r in rows for i in r['full_view_ids']}
        diameters=[objects[i]['diam_km'] for i in ids if objects[i].get('diam_km') is not None]
        result[split]=dict(records=len(rows),unique_master_tiles=len({r['tile_id'] for r in rows}),
            positive_records=sum(bool(r['label_ids']) for r in rows),
            zero_label_records_not_automatically_verified=sum(not r['label_ids'] for r in rows),
            training_candidate_records=sum(r.get('training_eligible',False) for r in rows),
            unique_labeled_craters=len(ids),unique_full_view_craters=len(full),
            unique_fragment_only_craters=len(ids-full),annotation_rows=sum(len(r['label_ids']) for r in rows),
            ignored_objects_by_reason=dict(Counter(x['reason'] for r in rows for x in r['ignored_objects'])),
            usable_loss_pixels_with_overlap_duplicates=sum(r['usable_loss_pixels'] for r in rows),
            excluded_loss_pixels_with_overlap_duplicates=sum(r['total_pixels']-r['usable_loss_pixels'] for r in rows),
            labeled_diam_km_min=min(diameters) if diameters else None,
            labeled_diam_km_max=max(diameters) if diameters else None,
            labeled_objects_missing_valid_diam_km=sum(objects[i].get('diam_km') is None for i in ids))
    return result


def burn(geometry, bounds, shape):
    left,bottom,right,top=bounds
    t=from_origin(left,top,(right-left)/shape[1],(top-bottom)/shape[0])
    if geometry.is_empty:
        return np.zeros(shape,dtype='uint8')
    return rasterize([(mapping(geometry),1)],out_shape=shape,transform=t,
                     all_touched=True,dtype='uint8')


class MatrixProject:
    def __init__(self,cfg):
        self.cfg=cfg
        if not 0<=cfg.min_train_usable_fraction<=1:
            raise ValueError('min_train_usable_fraction must be in [0,1].')
        if cfg.image_size%32 or cfg.image_size<32 or not 0<=cfg.overlap<1:
            raise ValueError('Use a positive image_size divisible by 32 and overlap in [0,1).')
        if len(cfg.split_fractions)!=3 or min(cfg.split_fractions)<=0 or not math.isclose(sum(cfg.split_fractions),1):
            raise ValueError('Three positive split fractions summing to 1 are required.')
        if cfg.annotation_policy not in ('review_required','supplied_catalog_as_provided'):
            raise ValueError('Unknown annotation policy.')
        if cfg.annotation_policy=='supplied_catalog_as_provided' and not cfg.annotation_use_note.strip():
            raise ValueError('Record the explicit data-use instruction for as-provided annotations.')
        base=Path(cfg.base_dir)
        self.rasters=inspect_rasters([base/f for f in cfg.rasters])
        raw_craters=gpd.read_file(base/cfg.crater_file)
        self.source_objects=source_metadata(raw_craters,cfg.source_id_field)
        self.source_crs_wkt=raw_craters.crs.to_wkt() if raw_craters.crs else None
        self.source_crater_bounds=raw_craters.total_bounds.tolist()
        self.craters=to_numeric_grid(raw_craters)
        raw_units=gpd.read_file(base/cfg.units_file)
        self.source_units_crs_wkt=raw_units.crs.to_wkt() if raw_units.crs else None
        self.source_units_bounds=raw_units.total_bounds.tolist()
        units=to_numeric_grid(raw_units,cfg.units_latitude_type)
        lda_pattern=r'(?i)^LDA(?:\s|$)'
        selection=units['Area_Name'].fillna('').astype(str).str.strip().str.match(lda_pattern)
        if not selection.any():
            raise ValueError('No LDA units found; inspect Area_Name before proceeding.')
        self.forbidden=unary_union(list(units.loc[selection].geometry))
        self.lda_selection=dict(pattern=lda_pattern,selected_count=int(selection.sum()),
                                selected_names=units.loc[selection,'Area_Name'].astype(str).tolist(),
                                selected_source_rows=[json_value(v) for v in raw_units.index[selection]],
                                all_area_name_counts={str(k):int(v) for k,v in raw_units['Area_Name'].fillna('').value_counts().items()})
        self.coverage=unary_union([box(*r['bounds']) for r in self.rasters])
        self.aoi=box(*self.craters.total_bounds)
        self.science_region=self.aoi.intersection(self.coverage).difference(self.forbidden)
        self.polygons=list(self.craters.geometry)
        self.tree=STRtree(self.polygons)
        self.boxes=[box(*g.bounds) for g in self.polygons]
        min_side=min(min(g.bounds[2]-g.bounds[0],g.bounds[3]-g.bounds[1]) for g in self.boxes)
        native=self.rasters[0]['resolution']
        factor=cfg.downsample if cfg.downsample is not None else min(4,max(1,math.floor(min_side/(cfg.min_target_pixels*native))))
        if not isinstance(factor,int) or factor<1:
            raise ValueError('downsample must be a positive integer or None.')
        self.mpp=native*factor
        self.side=cfg.image_size*self.mpp
        self.step_pixels=round(cfg.image_size*(1-cfg.overlap))
        if self.step_pixels<1 or not math.isclose(self.step_pixels,cfg.image_size*(1-cfg.overlap)):
            raise ValueError('Overlap must produce an integer output-pixel stride.')
        self.step=self.step_pixels*self.mpp
        xmin,ymin,xmax,ymax=self.aoi.bounds
        self.ox=min(r['bounds'][0] for r in self.rasters)
        self.oy=max(r['bounds'][3] for r in self.rasters)
        if cfg.grid_origin is not None:
            if len(cfg.grid_origin)!=2 or not all(math.isfinite(float(v)) for v in cfg.grid_origin):
                raise ValueError('grid_origin must contain finite easting/northing values.')
            self.ox,self.oy=map(float,cfg.grid_origin)
            for value,reference in zip((self.ox,self.oy),(self.rasters[0]['bounds'][0],self.rasters[0]['bounds'][3])):
                pixels=(value-reference)/native
                if not math.isclose(pixels,round(pixels),abs_tol=1e-3):
                    raise ValueError('Frozen grid origin is not aligned to source pixels.')
        c0=math.floor((xmin-self.ox)/self.step)
        c1=math.floor((xmax-self.ox)/self.step)
        r0=math.floor((self.oy-ymax)/self.step)
        r1=math.floor((self.oy-ymin)/self.step)
        self.tiles=[]
        for row in range(r0,r1+1):
            for col in range(c0,c1+1):
                left,top=self.ox+col*self.step,self.oy-row*self.step
                footprint=box(left,top-self.side,left+self.side,top)
                available=footprint.intersection(self.aoi).intersection(self.coverage)
                allowed=available.difference(self.forbidden)
                if available.area==0:
                    status='no_imagery'
                elif allowed.area==0:
                    status='fully_forbidden'
                elif footprint.intersection(self.forbidden).area>0:
                    status='mixed'
                else:
                    status='clear'
                self.tiles.append(dict(id=f'r{row:+06d}_c{col:+06d}',row=row,col=col,
                                       bounds=list(footprint.bounds),status=status,
                                       usable_fraction=allowed.area/footprint.area))
        self.tiles_by_position={(t['row'],t['col']):t for t in self.tiles}
        self.regions={}
        edge=xmin
        for i,(name,fraction) in enumerate(zip(('train','val','test'),cfg.split_fractions)):
            next_edge=xmax if i==2 else edge+(xmax-xmin)*fraction
            self.regions[name]=box(edge,ymin,next_edge,ymax)
            edge=next_edge
        self.objects=[]
        for i,bounds in enumerate(self.boxes):
            owner=next((s for s,region in self.regions.items() if region.covers(bounds)),None)
            if not self.coverage.covers(bounds):
                reason='outside_imagery_bounds'
            elif bounds.intersects(self.forbidden):
                reason='touches_LDA_boundary'
            elif owner is None:
                reason='crosses_split_boundary'
            elif min(bounds.bounds[2]-bounds.bounds[0],bounds.bounds[3]-bounds.bounds[1])/self.mpp<cfg.min_label_pixels:
                reason='below_one_output_pixel'
            else:
                reason='eligible'
            self.objects.append(dict(id=i,**self.source_objects[i],bounds=list(bounds.bounds),split=owner,reason=reason,
                                     larger_than_tile=max(bounds.bounds[2]-bounds.bounds[0],bounds.bounds[3]-bounds.bounds[1])>self.side))
        self.summary=dict(rows=r1-r0+1,columns=c1-c0+1,total_grid_cells=len(self.tiles),
                          cell_status_counts=dict(Counter(t['status'] for t in self.tiles)),
                          native_m_per_pixel=native,output_m_per_pixel=self.mpp,
                          downsample=factor,image_size=cfg.image_size,stride_pixels=self.step_pixels,
                          overlap_pixels=cfg.image_size-self.step_pixels,
                          smallest_crater_short_side_m=min_side,smallest_crater_pixels=min_side/self.mpp,
                          smallest_crater_short_side_ids=[i for i,g in enumerate(self.boxes)
                            if math.isclose(min(g.bounds[2]-g.bounds[0],g.bounds[3]-g.bounds[1]),min_side,abs_tol=1e-6)],
                          object_status_counts=dict(Counter(o['reason'] for o in self.objects)),
                          large_crater_ids=[o['id'] for o in self.objects if o['larger_than_tile']],
                          eligible_large_crater_ids=[o['id'] for o in self.objects if o['larger_than_tile'] and o['reason']=='eligible'],
                          excluded_large_craters=[dict(id=o['id'],reason=o['reason']) for o in self.objects if o['larger_than_tile'] and o['reason']!='eligible'],
                          smallest_source_diam_km=min((o['diam_km'] for o in self.objects if o['diam_km'] is not None),default=None),
                          physical_size_note='Diam_km is retained as a source attribute; bbox metres are projected grid measurements, not certified physical diameters.')

    def pilot(self,rows=3,cols=3):
        # A contiguous block near an LDA edge, never scattered object-centered crops.
        candidates=[]
        for tile in self.tiles:
            block=[self.tiles_by_position.get((tile['row']+r,tile['col']+c))
                   for r in range(rows) for c in range(cols)]
            if any(t is None for t in block):
                continue
            counts=Counter(t['status'] for t in block)
            score=(int(counts['mixed']>0 and counts['clear']>0),
                   counts['mixed']+counts['clear'],counts['mixed'])
            candidates.append((score,block))
        if not candidates:
            return self.tiles
        return max(candidates,key=lambda v:v[0])[1]

    def read(self,sources,tile):
        arr,_=merge(sources,bounds=tile['bounds'],res=(self.mpp,self.mpp),indexes=[1],
                    dtype='float32',nodata=float('nan'),resampling=Resampling.average)
        arr=arr[0]
        n=self.cfg.image_size
        if arr.shape!=(n,n):
            raise ValueError(f'Unexpected window shape: {arr.shape}')
        # Conservative forbidden edge: all pixels touched by LDA are forbidden.
        science=np.isfinite(arr)&(burn(self.aoi,tile['bounds'],arr.shape)>0)
        science &= burn(self.forbidden,tile['bounds'],arr.shape)==0
        return arr,science

    def pixel_split_masks(self,tile,science):
        # Own each OUTPUT pixel by its world-coordinate center. Complementary
        # split masks are exactly disjoint, including pixels on a split boundary.
        n=self.cfg.image_size
        left,bottom,right,top=tile['bounds']
        # Repeated overlap centers use the SAME global integer pixel index,
        # avoiding different floating-point addition orders at split boundaries.
        global_columns=tile['col']*self.step_pixels+np.arange(n)
        xx=self.ox+(global_columns+.5)*self.mpp
        masks={}
        for i,(name,region) in enumerate(self.regions.items()):
            lo,_,hi,_=region.bounds
            columns=(xx>=lo)&((xx<=hi) if i==2 else (xx<hi))
            masks[name]=science & columns[None,:]
        return masks

    def labels_and_loss_mask(self,tile,split,valid):
        n=self.cfg.image_size
        left,bottom,right,top=tile['bounds']
        footprint=box(*tile['bounds'])
        proposed=[]
        ignored=[]
        fragments=[]
        for value in sorted(self.tree.query(footprint,predicate='intersects')):
            index=int(value)
            geom=self.polygons[index]
            visible=geom.intersection(footprint)
            if visible.area<=0:
                continue
            clipped=box(*visible.bounds)
            x1,y1,x2,y2=clipped.bounds
            pixel_bounds=[(x1-left)/self.mpp,(top-y2)/self.mpp,
                          (x2-left)/self.mpp,(top-y1)/self.mpp]
            object_info=self.objects[index]
            if object_info['reason']!='eligible' or object_info['split']!=split:
                ignored.append((index,clipped,object_info['reason']))
            elif min(x2-x1,y2-y1)/self.mpp<self.cfg.min_label_pixels:
                ignored.append((index,clipped,'tiny_tile_edge_fragment'))
            else:
                proposed.append((index,clipped,pixel_bounds))
                if not footprint.covers(self.boxes[index]):
                    fragments.append(index)
        loss_mask=valid.copy()
        # Ignore the complete visible box of a rejected/ambiguous crater, so its
        # non-glacier fragment is not silently trained as negative background.
        for _,geometry,_ in ignored:
            loss_mask[burn(geometry,tile['bounds'],(n,n))>0]=False
        labels=[]; ids=[]
        # If an ignore rectangle overlaps another target, propagate the ignore.
        # This is conservative and explicitly logged for human review.
        remaining=proposed
        while True:
            kept=[]; changed=False
            for index,geometry,pixels in remaining:
                raster_box=burn(geometry,tile['bounds'],(n,n))>0
                if not loss_mask[raster_box].all():
                    ignored.append((index,geometry,'bbox_touches_ignored_or_missing_pixels'))
                    loss_mask[raster_box]=False
                    changed=True
                else:
                    kept.append((index,geometry,pixels))
            remaining=kept
            if not changed:
                break
        center_ids=[]
        for index,geometry,(x1,y1,x2,y2) in remaining:
            labels.append([0,(x1+x2)/(2*n),(y1+y2)/(2*n),(x2-x1)/n,(y2-y1)/n])
            ids.append(index)
            cx,cy=self.boxes[index].centroid.coords[0]
            px,py=math.floor((cx-left)/self.mpp),math.floor((top-cy)/self.mpp)
            if 0<=px<n and 0<=py<n and loss_mask[py,px]:
                center_ids.append(index)
        return labels,loss_mask,dict(label_ids=ids,eval_ids=[],center_visible_ids=center_ids,
                                     full_view_ids=[i for i in ids if i not in fragments],
                                     partial_tile_ids=[i for i in fragments if i in ids],
                                     ignored_objects=[dict(id=i,reason=reason) for i,_,reason in ignored])

    def plot(self,tiles=None):
        import matplotlib.pyplot as plt
        from matplotlib.collections import PatchCollection
        from matplotlib.patches import Rectangle
        selected=self.tiles if tiles is None else tiles
        fig,ax=plt.subplots(figsize=(12,9))
        gpd.GeoSeries([self.forbidden],crs=GRID_CRS).plot(ax=ax,color='dodgerblue',alpha=.45)
        patches=[Rectangle((t['bounds'][0],t['bounds'][1]),self.side,self.side) for t in selected]
        ax.add_collection(PatchCollection(patches,facecolor='none',edgecolor='#555555',linewidth=.3))
        self.craters.boundary.plot(ax=ax,color='black',linewidth=.5,aspect=None)
        extent=unary_union([box(*t['bounds']) for t in selected]).bounds
        ax.set_xlim(extent[0],extent[2]); ax.set_ylim(extent[1],extent[3]); ax.set_aspect('equal')
        if tiles is not None:
            for tile in selected:
                left,bottom,right,top=tile['bounds']
                ax.text(left+self.side*.35,top-self.side*.55,f"R{tile['row']} C{tile['col']}",fontsize=9)
        ax.set_title('Full regular matrix — no cells removed; blue = forbidden LDA')
        return fig

    def export(self,full=False):
        cfg=self.cfg; out=Path(cfg.output_dir)
        if out.exists() and any(out.iterdir()):
            raise FileExistsError('Choose a fresh output_dir; exports are not overwritten.')
        out.mkdir(parents=True,exist_ok=True)
        selected=self.tiles if full else self.pilot()
        manifest=[]; shown={}; records=[]
        preview_ids={t['id'] for t in self.pilot()}
        with ExitStack() as stack:
            sources=[stack.enter_context(rasterio.open(r['path'])) for r in self.rasters]
            sample=[]
            calibration=[t for t in self.tiles if box(*t['bounds']).intersects(self.regions['train']) and t['usable_fraction']>0]
            random.Random(cfg.seed).shuffle(calibration)
            for tile in calibration[:32]:
                arr,science=self.read(sources,tile)
                allowed=self.pixel_split_masks(tile,science)['train']
                values=arr[::8,::8][allowed[::8,::8]]
                if values.size:
                    sample.append(values)
            if not sample:
                raise ValueError('No usable training-area pixels for image contrast calibration.')
            low,high=np.percentile(np.concatenate(sample),[2,98]).tolist()
            if high<=low:
                raise ValueError('Calibration samples have no intensity range.')
            for j,tile in enumerate(selected):
                arr,science=self.read(sources,tile)
                safe=np.nan_to_num(arr,nan=low,posinf=high,neginf=low)
                image=np.rint(np.clip((safe-low)/(high-low),0,1)*255).astype('uint8')
                image[~science]=cfg.fill_value
                for folder in ('images','science_masks'):
                    (out/folder).mkdir(exist_ok=True)
                Image.fromarray(image).convert('RGB').save(out/'images'/f"{tile['id']}.png")
                Image.fromarray(science.astype('uint8')*255).save(out/'science_masks'/f"{tile['id']}.png")
                if tile['id'] in preview_ids:
                    shown[tile['id']]=image
                tile_records=0;attempts=[]
                for split,valid in self.pixel_split_masks(tile,science).items():
                    if not valid.any():
                        attempts.append(dict(split=split,status='no_initial_usable_pixels',ignored_objects=[]))
                        continue
                    labels,loss_mask,details=self.labels_and_loss_mask(tile,split,valid)
                    attempts.append(dict(split=split,status='usable_record' if loss_mask.any() else 'all_pixels_ignored_after_object_policy',
                        ignored_objects=details['ignored_objects'],usable_loss_pixels=int(loss_mask.sum())))
                    if not loss_mask.any():
                        continue
                    for folder in ('loss_masks','labels'):
                        (out/folder/split).mkdir(parents=True,exist_ok=True)
                    mask_path=f"loss_masks/{split}/{tile['id']}.png"
                    label_path=f"labels/{split}/{tile['id']}.txt"
                    Image.fromarray(loss_mask.astype('uint8')*255).save(out/mask_path)
                    (out/label_path).write_text(''.join('0 '+' '.join(f'{x:.8f}' for x in label[1:])+'\n' for label in labels))
                    fraction=float(loss_mask.mean())
                    records.append(dict(tile_id=tile['id'],row=tile['row'],col=tile['col'],
                                        split=split,bounds=tile['bounds'],mpp=self.mpp,
                                        usable_loss_fraction=fraction,usable_loss_pixels=int(loss_mask.sum()),
                                        total_pixels=int(loss_mask.size),
                                        training_eligible=bool(split=='train' and fraction>=cfg.min_train_usable_fraction),
                                        training_exclusion_reason='below_min_train_usable_fraction' if split=='train' and fraction<cfg.min_train_usable_fraction else None,
                                        annotation_review_status=('catalog_as_provided_unverified' if cfg.annotation_policy=='supplied_catalog_as_provided'
                                            else 'source_review_declared' if cfg.review_complete else 'requires_source_catalog_review'),
                                        image=f"images/{tile['id']}.png",mask=mask_path,
                                        labels=label_path,**details))
                    tile_records+=1
                manifest.append(dict(**tile,exported_versions=tile_records,
                                     split_attempts=attempts,
                                     actual_usable_fraction=float(science.mean())))
                if j%50==0:
                    print(f'Read {j+1}/{len(selected)} aligned cells',flush=True)
        audit=record_coverage(self.objects,records,[a for cell in manifest for a in cell['split_attempts']])
        metadata=dict(dataset_schema_version=2,adapter_contract='preassignment_compact_v2',
                      annotation_use=dict(policy=cfg.annotation_policy,user_instruction=cfg.annotation_use_note,
                          completeness_certified=False,zero_label_records_verified_negative=False),
                      config=asdict(cfg),summary=self.summary,objects=self.objects,
                      full_grid_export=full,contrast=[low,high],
                      record_counts=dict(Counter(r['split'] for r in records)),
                      actual_evaluation_craters={s:sorted({i for r in records if r['split']==s for i in r['eval_ids']}) for s in self.regions},
                      primary_truth_craters={s:[o['id'] for o in self.objects if o['reason']=='eligible' and o['split']==s] for s in self.regions},
                      evaluation_policy='All globally eligible whole catalog boxes remain GT, including large/fragment-only/unrepresented objects. Ownership counts represented objects once; it does not define the GT denominator.',
                      coverage_status_counts=dict(Counter(x['status'] for x in audit)),
                      split_report=split_report(self.objects,records),
                      mask_policy='anchor-center loss ignore; prediction-center evaluation ignore; ambiguous crater boxes ignored',
                      provenance=dict(rasters=self.rasters,units_latitude_type=cfg.units_latitude_type,
                        source_crater_crs_wkt=self.source_crs_wkt,source_crater_bounds=self.source_crater_bounds,
                        source_units_crs_wkt=self.source_units_crs_wkt,source_units_bounds=self.source_units_bounds,
                        lda_selection=self.lda_selection,
                        vector_file_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                            for stem in (Path(cfg.crater_file).stem,Path(cfg.units_file).stem)
                            for ext in ('.shp','.shx','.dbf','.prj','.cpg')
                            if (p:=Path(cfg.base_dir)/(stem+ext)).is_file()}))
        (out/'project.json').write_text(json.dumps(metadata,indent=2))
        (out/'master_grid.jsonl').write_text(''.join(json.dumps(t)+'\n' for t in self.tiles))
        (out/'exported_cells.jsonl').write_text(''.join(json.dumps(t)+'\n' for t in manifest))
        (out/'records.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))
        (out/'coverage_audit.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in audit))
        write_review_templates(out,metadata,records)
        (out/'project.json').write_text(json.dumps(metadata,indent=2))
        from dataset_audit import low_area_report
        (out/'low_area_audit.json').write_text(json.dumps(low_area_report(out),indent=2))
        (out/'annotation_use_decision.json').write_text(json.dumps(metadata['annotation_use'],indent=2))
        (out/'REVIEW_FIRST.txt').write_text('Use the supplied crater catalog as provided when configured. Its completeness and blank-label terrain are unverified. Standard YOLO training ignores neither these masks nor split-specific hidden pixels. This is preparation only; no research training or full export has been authorized by this notebook.\n')
        self.contact_sheet(out,selected,shown)
        self.label_preview(out,records,preview_ids)
        return out

    def label_preview(self,out,records,preview_ids):
        selected=[r for r in records if r['tile_id'] in preview_ids][:9]
        if not selected:
            return
        thumb=256
        sheet=Image.new('RGB',(3*thumb,math.ceil(len(selected)/3)*(thumb+24)),(30,30,30))
        pen=ImageDraw.Draw(sheet)
        for i,record in enumerate(selected):
            image=np.asarray(Image.open(out/record['image']).convert('RGB')).copy()
            mask=np.asarray(Image.open(out/record['mask']).convert('L'))>0
            image[~mask]=self.cfg.fill_value
            image=Image.fromarray(image).resize((thumb,thumb))
            boxes=ImageDraw.Draw(image)
            for line in (out/record['labels']).read_text().splitlines():
                _,xc,yc,w,h=map(float,line.split())
                boxes.rectangle(((xc-w/2)*thumb,(yc-h/2)*thumb,
                                 (xc+w/2)*thumb,(yc+h/2)*thumb),outline='lime',width=1)
            x=(i%3)*thumb;y=(i//3)*(thumb+24)
            sheet.paste(image,(x,y))
            pen.text((x+4,y+thumb+4),f"{record['tile_id']} {record['split']}",fill='white')
        sheet.save(out/'loss_label_preview.png')

    def contact_sheet(self,out,tiles,images):
        selected=self.pilot()
        # For a full export choose the same contiguous 3x3 area, not scattered samples.
        selected=[t for t in selected if t['id'] in images]
        if not selected:
            return
        rows=sorted({t['row'] for t in selected}); cols=sorted({t['col'] for t in selected})
        thumb=256
        sheet=Image.new('RGB',(len(cols)*thumb,len(rows)*(thumb+24)),(30,30,30))
        pen=ImageDraw.Draw(sheet)
        for tile in selected:
            image=Image.fromarray(images[tile['id']]).convert('RGB').resize((thumb,thumb))
            x=cols.index(tile['col'])*thumb; y=rows.index(tile['row'])*(thumb+24)
            sheet.paste(image,(x,y))
            pen.text((x+4,y+thumb+4),f"R{tile['row']} C{tile['col']} — {tile['status']}",fill='white')
        sheet.save(out/'matrix_preview.png')
        # Spatial montage: paste the squares at their actual overlap stride.
        stride=round(thumb*self.step_pixels/self.cfg.image_size)
        width=(len(cols)-1)*stride+thumb;height=(len(rows)-1)*stride+thumb
        mosaic=Image.new('RGB',(width,height),(114,114,114))
        for tile in selected:
            picture=Image.fromarray(images[tile['id']]).convert('RGB').resize((thumb,thumb))
            x=cols.index(tile['col'])*stride;y=rows.index(tile['row'])*stride
            mosaic.paste(picture,(x,y))
        overlay=Image.new('RGBA',mosaic.size,(0,0,0,0));marks=ImageDraw.Draw(overlay)
        for c in range(1,len(cols)):
            marks.rectangle((c*stride,0,(c-1)*stride+thumb,height),fill=(255,210,0,38))
        for r in range(1,len(rows)):
            marks.rectangle((0,r*stride,width,(r-1)*stride+thumb),fill=(0,180,255,38))
        mosaic=Image.alpha_composite(mosaic.convert('RGBA'),overlay)
        marks=ImageDraw.Draw(mosaic)
        for tile in selected:
            x=cols.index(tile['col'])*stride;y=rows.index(tile['row'])*stride
            marks.rectangle((x,y,x+thumb-1,y+thumb-1),outline='white',width=1)
            marks.text((x+5,y+5),f"R{tile['row']} C{tile['col']}",fill='white',stroke_width=1,stroke_fill='black')
        mosaic.convert('RGB').save(out/'overlap_preview.png')
