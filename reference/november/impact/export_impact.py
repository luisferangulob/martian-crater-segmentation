"""Separate QGIS off-glacier terrain candidates; no circular model."""
import csv,json,math,sys
from pathlib import Path
import numpy as np
from osgeo import gdal,ogr,osr
from gis_windows import PX,K,X0,Y0,Sources,features,union_all,normalize

root=Path(sys.argv[1]);run=root/'preliminary_impacts';out=run/'deliverables';out.mkdir(exist_ok=True)
assert json.loads((run/'RUN_STATUS.json').read_text())['status']=='training_inference_complete'
src=Sources(root);srs=osr.SpatialReference(wkt=src.crs);srs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
manifest=json.loads((run/'DATASET_AUDIT.json').read_text());scale=manifest['model_input_shape'][0] and 8*PX
v=ogr.Open(str(root/'reports/source_geometry_audit.gpkg'));impacts=features(v,'preliminary_impacts');units=features(v,'preliminary_units_v2_d')
ldas=union_all([g for i,g,p in units if p['properties']['Area_Name'].startswith('LDA ')])
domain=union_all([g for _,g,_ in units]).Difference(ldas).Difference(union_all([g.Buffer(256*PX) for _,g,_ in impacts]))
pred=run/'predictions';d=json.loads((pred/'CANDIDATES.json').read_text());assert d['status']=='completed'
assert (out/'unverified_impact_candidates.gpkg').exists() is False
db=ogr.GetDriverByName('GPKG').CreateDataSource(str(out/'unverified_impact_candidates.gpkg'))
schema=dict(candidate_id=ogr.OFTInteger,class_name=ogr.OFTString,model=ogr.OFTString,region=ogr.OFTString,confidence=ogr.OFTReal,source_raster=ogr.OFTString,source_raster_pixel_x=ogr.OFTReal,source_raster_pixel_y=ogr.OFTReal,native_grid_x=ogr.OFTReal,native_grid_y=ogr.OFTReal,center_e=ogr.OFTReal,center_n=ogr.OFTReal,net_mask_pixels=ogr.OFTInteger,area_map_m2=ogr.OFTReal,width_map_m=ogr.OFTReal,height_map_m=ogr.OFTReal,bbox=ogr.OFTString,truncated=ogr.OFTInteger,quality_flags=ogr.OFTString)
layer=db.CreateLayer('unverified_preliminary_impacts',srs,ogr.wkbMultiPolygon)
for name,typ in schema.items():layer.CreateField(ogr.FieldDefn(name,typ))
seen=[]
def multipoly(g):
    result=ogr.Geometry(ogr.wkbMultiPolygon)
    def f(w):
        t=w.GetGeometryName()
        if t=='POLYGON':result.AddGeometry(w)
        elif t in ('GEOMETRYCOLLECTION','MULTIPOLYGON'):
            for j in range(w.GetGeometryCount()):f(w.GetGeometryRef(j))
    f(g);return result
for row in d['candidates']:
    with np.load(pred/row['file']) as a:m=a['mask'];x=int(a['x']);y=int(a['y'])
    h,w=m.shape;r=gdal.GetDriverByName('MEM').Create('',w,h,1,gdal.GDT_Byte);r.SetGeoTransform((X0+x*scale,scale,0,Y0-y*scale,0,-scale));r.SetProjection(src.crs);band=r.GetRasterBand(1);band.WriteArray(m.astype(np.uint8))
    mem=ogr.GetDriverByName('Memory').CreateDataSource('');polys=mem.CreateLayer('m',srs,ogr.wkbPolygon);gdal.Polygonize(band,band,polys,-1)
    g=ogr.Geometry(ogr.wkbMultiPolygon)
    for f in polys:g.AddGeometry(f.GetGeometryRef())
    if not g.IsValid():g=multipoly(g.MakeValid())
    original=g.GetArea();g=multipoly(g.Intersection(domain))
    if g.IsEmpty():continue
    assert g.IsValid() and abs(g.GetArea()-g.Intersection(domain).GetArea())<1.
    a,b,c,t=g.GetEnvelope();cx,cy=g.Centroid().GetPoint_2D();px,py=(cx-X0)/PX,(Y0-cy)/PX;matches=[(p.name,i,j) for p,_,i,j,W,H in src.entries if i<=px<i+W and j<=py<j+H]
    name,rx,ry=matches[0] if len(matches)==1 else (None,None,None)
    if name:
        name=name.replace('_cropped','').replace('_official_project_window','')
        # Report original mosaic coordinates, not the cutout-relative row/column.
        rx=round((float(name.split('_E')[1].split('_')[0])*K-X0)/PX)
        lat=float(name.split('_N')[1].split('_')[0])+4
        ry=round((Y0-lat*K)/PX)
    flags=[]
    if row['truncated'] or g.GetArea()<original-.1:flags.append('inference_boundary_or_domain_clip')
    if g.GetGeometryCount()>1:flags.append('disconnected')
    value=dict(candidate_id=row['instance_id'],class_name='preliminary_impacts',model='YOLOv8n-seg fixed 8:1 CTX',region='mapped remaining off-glacier terrain',confidence=row['confidence'],source_raster=name,source_raster_pixel_x=px-rx if name else None,source_raster_pixel_y=py-ry if name else None,native_grid_x=px,native_grid_y=py,center_e=cx,center_n=cy,net_mask_pixels=int(m.sum()),area_map_m2=g.GetArea(),width_map_m=b-a,height_map_m=t-c,bbox=json.dumps([a,c,b,t]),truncated=int(bool(flags and flags[0].startswith('inference_'))),quality_flags=';'.join(flags) or 'terrain_candidate_unverified')
    ft=ogr.Feature(layer.GetLayerDefn());ft.SetGeometry(g)
    for key,vv in value.items():
        if vv is not None:ft.SetField(key,vv)
    layer.CreateFeature(ft);seen.append(value)
assert layer.GetFeatureCount()==len(seen);db=None
with (out/'impact_candidate_measurements.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(schema));w.writeheader();w.writerows(seen)
s=np.array([r['confidence'] for r in seen]);a=np.array([r['area_map_m2'] for r in seen])
result=dict(raw_masks=d['raw'],after_mask_NMS=d['retained'],exported_candidates=len(seen),truncated=sum(r['truncated'] for r in seen),confidence_quantiles=np.quantile(s,[0,.25,.5,.75,1]).tolist() if len(s) else None,area_map_m2_quantiles=np.quantile(a,[0,.25,.5,.75,1]).tolist() if len(a) else None,native_inference_windows=d['windows'],inference_protocol='Fixed 8:1, 512 cells at ~40 projected map metres/cell; separate source mask geometry not resampled for training audit; no circle fit.')
(out/'IMPACT_CANDIDATE_SUMMARY.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
