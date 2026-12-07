"""Derive instance targets from preserved source polygons; never regenerate imagery.

Run in the existing geospatial preparation environment, not the GPU venv.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import zipfile

import geopandas as gpd
import numpy as np
from PIL import Image
from rasterio.features import rasterize
from rasterio.transform import from_origin
from shapely.geometry import box, mapping
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--archive', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--helpers', type=Path, required=True)
    a = ap.parse_args()
    sys.path.insert(0, str(a.helpers))
    from mars_grid import to_numeric_grid
    from matrix_data import source_metadata, burn
    out = a.out
    out.mkdir(parents=True, exist_ok=True)
    (out/'targets').mkdir(exist_ok=True)
    (out/'geometry').mkdir(exist_ok=True)
    (out/'visualizations').mkdir(exist_ok=True)
    with zipfile.ZipFile(a.archive) as z:
        meta = json.loads(z.read('project.json'))
        records = [json.loads(s) for s in z.read('records.jsonl').decode().splitlines() if s.strip()]
        vectors = out/'source_vectors'; vectors.mkdir(exist_ok=True)
        for name in z.namelist():
            if name.startswith('provenance/source_vectors/'):
                (vectors/Path(name).name).write_bytes(z.read(name))
        raw = gpd.read_file(vectors/'CRATER_EHellas_subregion1.shp')
        identities = source_metadata(raw, meta['config']['source_id_field'])
        projected = to_numeric_grid(raw, meta['config']['units_latitude_type'])
        polys = list(projected.geometry)
        for obj, identity, poly in zip(meta['objects'], identities, polys):
            if obj['source_geometry_sha256'] != identity['source_geometry_sha256']:
                raise ValueError('Source identity mismatch: '+str(obj['id']))
            if not np.allclose(obj['bounds'], poly.bounds, atol=1e-6, rtol=0):
                raise ValueError('Established Mars transformation mismatch: '+str(obj['id']))
        origin = np.asarray(meta['config']['grid_origin'])
        mpp = meta['summary']['output_m_per_pixel']
        n = meta['config']['image_size']
        summary_rows = []
        full_objects = []
        for obj, raw_poly, poly in zip(meta['objects'], raw.geometry, polys):
            xmin,ymin,xmax,ymax = poly.bounds
            gx = int(np.floor((xmin-origin[0])/mpp))
            gy = int(np.floor((origin[1]-ymax)/mpp))
            gw = int(np.ceil((xmax-origin[0])/mpp))-gx+1
            gh = int(np.ceil((origin[1]-ymin)/mpp))-gy+1
            tf = from_origin(origin[0]+gx*mpp, origin[1]-gy*mpp, mpp, mpp)
            mask = rasterize([(mapping(poly),1)], out_shape=(gh,gw), transform=tf,
                             all_touched=True, dtype='uint8')
            np.savez_compressed(out/'geometry'/f"object_{obj['id']:04d}.npz",
                                packed=np.packbits(mask.reshape(-1)), shape=np.array(mask.shape),
                                xy=np.array([gx,gy]), bounds=np.array(poly.bounds))
            ext = [np.asarray(p.exterior.coords).tolist() for p in ([poly] if poly.geom_type=='Polygon' else poly.geoms)]
            full_objects.append(dict(**obj, pixel_origin=[gx,gy], mask_shape=[gh,gw],
                                     mask_file=f"geometry/object_{obj['id']:04d}.npz", projected_exteriors=ext))
            area_bbox = raw_poly.area/((raw_poly.bounds[2]-raw_poly.bounds[0])*(raw_poly.bounds[3]-raw_poly.bounds[1]))
            summary_rows.append(dict(id=obj['id'], vertices=len(raw_poly.exterior.coords),
                                     area_bbox=float(area_bbox), circularity=float(4*np.pi*raw_poly.area/raw_poly.length**2)))
        converted = []; zero_area = []; represented = set(); annotation_count=0
        for i, r in enumerate(records):
            bounds = r['bounds']; footprint = box(*bounds)
            with z.open(r['mask']) as f: valid = np.asarray(Image.open(f).convert('L'))>0
            masks=[]; ids=[]; boxes=[]; empty_ids=[]
            for identity in r['label_ids']:
                poly = polys[identity].intersection(footprint)
                mask = (burn(poly,bounds,(n,n))>0) & valid
                yy,xx=np.nonzero(mask)
                if not len(xx):
                    empty_ids.append(identity);zero_area.append(dict(tile_id=r['tile_id'],split=r['split'],id=identity))
                    continue
                x1,x2=int(xx.min()),int(xx.max()+1);y1,y2=int(yy.min()),int(yy.max()+1)
                boxes.append([(x1+x2)/2/n,(y1+y2)/2/n,(x2-x1)/n,(y2-y1)/n])
                masks.append(np.packbits(mask.reshape(-1)));ids.append(identity);represented.add(identity)
            path=out/'targets'/r['split'];path.mkdir(exist_ok=True)
            np.savez_compressed(path/(r['tile_id']+'.npz'),
                                masks=np.asarray(masks,dtype='uint8').reshape(-1,(n*n+7)//8),
                                ids=np.asarray(ids,dtype='int64'),
                                bboxes=np.asarray(boxes,dtype='float32').reshape(-1,4),
                                shape=np.asarray([n,n],dtype='int32'))
            converted.append(dict(**r,instance_file=f"targets/{r['split']}/{r['tile_id']}.npz",
                                  instance_ids=ids, polygon_empty_ids=empty_ids,
                                  instance_target='rasterized_source_polygon_intersect_original_loss_mask'))
            annotation_count+=len(ids)
            if (i+1)%500==0 or i+1==len(records):print(f'Polygon target records {i+1}/{len(records)}; instances {annotation_count}',flush=True)
        eligible={o['id'] for o in meta['objects'] if o['reason']=='eligible'}
        if represented != eligible:
            raise ValueError('Eligible polygon identities missing from target records: '+str(sorted(eligible-represented)))
        # Record-level labels and global whole-catalog targets are both retained.
        (out/'segmentation_records.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in converted))
        dump(out/'segmentation_objects.json',full_objects)
        dump(out/'source_project_snapshot.json',meta)
        interpretation=dict(
            interpretation='regular_catalog_footprints_not_detailed_hand_traced_crater_rims',
            basis='All 286 source geometries have the same high vertex count and almost identical ellipse-like area/bounding-box ratios; imagery comparisons are supplied.',
            source_vertex_counts=sorted({r['vertices'] for r in summary_rows}),
            median_area_bbox=float(np.median([r['area_bbox'] for r in summary_rows])),
            median_circularity=float(np.median([r['circularity'] for r in summary_rows])),
            metric_label='exploratory supplied-catalog polygon-footprint reference',
            no_rectangular_segmentation_targets=True, independent_rim_accuracy_certified=False)
        dump(out/'polygon_interpretation.json',interpretation)
        # A small, fixed train/validation comparison, never test-based selection.
        choices=[]
        for identity in (173,0,29,14,49,160):
            candidates=[r for r in converted if identity in r['instance_ids'] and r['split']!='test']
            if candidates:
                candidates.sort(key=lambda r:(identity not in r['full_view_ids'],-r['usable_loss_fraction']))
                choices.append((identity,candidates[0]))
        choices=choices[:5]
        fig,axs=plt.subplots(len(choices),3,figsize=(12,4*len(choices)),squeeze=False)
        for row,(identity,r) in enumerate(choices):
            with z.open(r['master_image']) as f: image=np.asarray(Image.open(f).convert('RGB'))
            with z.open(r['mask']) as f: valid=np.asarray(Image.open(f))>0
            data=np.load(out/r['instance_file']);idx=list(data['ids']).index(identity)
            mask=np.unpackbits(data['masks'][idx],count=n*n).reshape(n,n).astype(bool)
            yy,xx=np.nonzero(mask);pad=max(20,int(max(np.ptp(xx)+1,np.ptp(yy)+1)*.2))
            xlo=max(0,int(xx.min())-pad);xhi=min(n,int(xx.max())+pad+1)
            ylo=max(0,int(yy.min())-pad);yhi=min(n,int(yy.max())+pad+1)
            left,bottom,right,top=r['bounds']
            for col in range(3):
                ax=axs[row,col];ax.imshow(image)
                ax.set_xlim(xlo,xhi);ax.set_ylim(yhi,ylo);ax.axis('off')
                ax.set_title(f"{r['split']} crater {identity}: "+('original CTX' if col==0 else 'source polygon outline' if col==1 else 'actual polygon mask target'))
            for polygon in ([polys[identity]] if polys[identity].geom_type=='Polygon' else polys[identity].geoms):
                axy=np.asarray(polygon.exterior.coords);px=(axy[:,0]-left)/r['mpp'];py=(top-axy[:,1])/r['mpp']
                axs[row,1].plot(px,py,color='cyan',lw=1.2)
            rgba=np.zeros((n,n,4));rgba[mask]=[0,1,0,.38];rgba[~valid]=[.7,0,.8,.3]
            axs[row,2].imshow(rgba)
        fig.tight_layout();fig.savefig(out/'visualizations/source_polygon_interpretation.png',dpi=140);plt.close(fig)
        summary=dict(status='prepared',source_dataset_unchanged=True,images_regenerated=0,
                     records_by_split=dict(Counter(r['split'] for r in converted)),
                     instance_rows=annotation_count,eligible_ids=len(eligible),represented_ids=len(represented),
                     empty_polygon_fragments=zero_area,low_area_train_records_retained=sum(
                         r['split']=='train' and r['low_area_diagnostic']['below_threshold'] for r in converted),
                     mask_rasterization='established all_touched=True, native 640 pixels, then original loss-mask intersection',
                     ownership='original source IDs, label_ids, full_view/fragment flags and split ownership retained',
                     coordinate_transform='unchanged dataset code/mars_grid.py to_numeric_grid; all 286 transformed bounds match source project',
                     interpretation=interpretation,validation_unique_denominator=len(meta['primary_truth_craters']['val']))
        dump(out/'preparation_report.json',summary)
        files=[p for p in out.rglob('*') if p.is_file() and p.name!='segmentation_target_manifest.json']
        dump(out/'segmentation_target_manifest.json',dict(sha256_by_path={
            p.relative_to(out).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in files}))
        print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':main()
