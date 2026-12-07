"""QGIS candidate layers and auditable diameter measurements. No training/inference."""
import csv,json,math,sys
from pathlib import Path
import numpy as np
from osgeo import gdal,ogr,osr
from gis_windows import PX,X0,Y0,Sources,features

root=Path(sys.argv[1]);run=root/'on_glacier_craters';out=run/'deliverables';out.mkdir(exist_ok=True)
audit=json.loads((run/'DATASET_AUDIT.json').read_text())
state=json.loads((run/'RUN_STATUS.json').read_text())
assert state['status']=='training_inference_complete',state
sources=Sources(root);srs=osr.SpatialReference(wkt=sources.crs);srs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
gdal.UseExceptions()
tmp=out/'candidate_vectors_new.gpkg';gp=out/'unverified_glacier_candidates.gpkg'
if tmp.exists():raise FileExistsError(tmp)
ds=ogr.GetDriverByName('GPKG').CreateDataSource(str(tmp))
schema=dict(instance_id=ogr.OFTInteger,model=ogr.OFTString,class_name=ogr.OFTString,region=ogr.OFTString,source_raster=ogr.OFTString,context_rasters=ogr.OFTString,confidence=ogr.OFTReal,source_px_x=ogr.OFTReal,source_px_y=ogr.OFTReal,grid_x_px=ogr.OFTReal,grid_y_px=ogr.OFTReal,center_e=ogr.OFTReal,center_n=ogr.OFTReal,bbox_map=ogr.OFTString,bbox_grid_px=ogr.OFTString,area_px=ogr.OFTInteger,area_map_m2=ogr.OFTReal,equivalent_diameter_px=ogr.OFTReal,equivalent_diameter_projected_m=ogr.OFTReal,fitted_circle_diameter_px=ogr.OFTReal,fitted_circle_diameter_projected_m=ogr.OFTReal,circle_fit_RMSE_px=ogr.OFTReal,truncated=ogr.OFTInteger,window_boundary_touch=ogr.OFTInteger,diameter_usable=ogr.OFTInteger,quality_flags=ogr.OFTString,interpretation=ogr.OFTString)
def empty_layer(name,fields):
    layer=ds.CreateLayer(name,srs,ogr.wkbMultiPolygon)
    for k,typ in fields.items():layer.CreateField(ogr.FieldDefn(k,typ))
    return layer

def polygonize(m,x,y):
    """Trace foreground cell edges and preserve the Mars grid affine."""
    h,w=m.shape;r=gdal.GetDriverByName('MEM').Create('',w,h,1,gdal.GDT_Byte)
    r.SetGeoTransform((X0+x*PX,PX,0,Y0-y*PX,0,-PX)); r.SetProjection(sources.crs)
    band=r.GetRasterBand(1);band.WriteArray(m.astype(np.uint8))
    v=ogr.GetDriverByName('Memory').CreateDataSource('');l=v.CreateLayer('mask',srs,ogr.wkbPolygon)
    gdal.Polygonize(band,band,l,-1)
    out=ogr.Geometry(ogr.wkbMultiPolygon)
    for f in l:out.AddGeometry(f.GetGeometryRef())
    if not out.IsValid():
        repaired=out.MakeValid()
        valid=ogr.Geometry(ogr.wkbMultiPolygon)
        def add_polygons(geom):
            if geom.GetGeometryName()=='POLYGON':valid.AddGeometry(geom)
            elif geom.GetGeometryName() in ('MULTIPOLYGON','GEOMETRYCOLLECTION'):
                for j in range(geom.GetGeometryCount()):add_polygons(geom.GetGeometryRef(j))
        add_polygons(repaired)
        out=valid
    assert out.IsValid() and abs(out.GetArea()-m.sum()*PX**2)<=.03,(out.GetArea(),m.sum()*PX**2)
    return out

def circle(g,cx,cy):
    exterior=g.GetGeometryRef(0).GetGeometryRef(0)
    p=np.array(exterior.GetPoints())[:,:2];p=(p-[cx,cy])/PX
    dp=np.diff(p,axis=0);length=np.sqrt((dp**2).sum(1));dist=np.r_[0.,np.cumsum(length)]
    if len(p)<9 or dist[-1]<20:return None
    q=np.linspace(0,dist[-1],max(64,min(512,math.ceil(dist[-1]))),endpoint=False)
    v=np.column_stack([np.interp(q,dist,p[:,i]) for i in (0,1)])
    pars=np.linalg.lstsq(np.column_stack([2*v,np.ones(len(v))]),(v**2).sum(1),rcond=None)[0]
    center=pars[:2];sq=pars[2]+(center**2).sum()
    if sq<=0:return None
    rad=math.sqrt(sq);d=np.linalg.norm(v-center,axis=1);rmse=float(np.sqrt(np.mean((d-rad)**2)))
    return 2*rad,rmse

def add(layer,g,row):
    f=ogr.Feature(layer.GetLayerDefn());f.SetGeometry(g)
    for k,v in row.items():
        if v is not None:f.SetField(k,v)
    layer.CreateFeature(f)

def export(label):
    p=run/'predictions'/label
    dat=json.loads((p/'CANDIDATES.json').read_text())
    assert dat['covers_all_source_valid_domain'] and dat['status']=='completed'
    layer=empty_layer('unverified_'+label,schema)
    assert len(dat['candidates'])==dat['retained'];rows=[]
    layer.StartTransaction()
    for row in dat['candidates']:
        with np.load(p/row['file']) as t:m=t['mask'];x,y=int(t['x']),int(t['y'])
        h,w=m.shape;yy,xx=np.nonzero(m);area=len(xx);gx=float(xx.mean()+x+.5);gy=float(yy.mean()+y+.5)
        names=[(path.name,a,b) for path,_,a,b,W,H in sources.entries if a<=gx<a+W and b<=gy<b+H]
        others=[path.name for path,_,a,b,W,H in sources.entries if np.any((x+xx>=a)&(x+xx<a+W)&(y+yy>=b)&(y+yy<b+H))]
        # A highly nonconvex mask's centroid might lie outside its observed raster footprint.
        # The observed source list remains available even if a unique source center cannot be given.
        source,a,b=names[0] if len(names)==1 else (None,None,None)
        cx,cy=X0+gx*PX,Y0-gy*PX;g=polygonize(m,x,y)
        eq=2*math.sqrt(area/math.pi);flags=[]
        if row['truncated']:flags.append('window_or_invalid_boundary')
        if min(h,w)<8 or eq<12:flags.append('under_resolved')
        if g.GetGeometryCount()!=1:flags.append('disconnected')
        elif g.GetGeometryRef(0).GetGeometryCount()!=1:flags.append('interior_holes')
        if max(h,w)/min(h,w)>1.8:flags.append('elongated')
        if row['bbox_fill']>.95 and eq>=12:flags.append('near_rectangle')
        fit=circle(g,cx,cy) if not flags else None
        if fit and fit[1]/(fit[0]/2)>.12:flags.append('poor_circle_fit');fit=None
        if fit is None and not flags:flags.append('fit_unavailable')
        reliable=not flags and fit is not None
        values=dict(instance_id=row['instance_id'],model='YOLOv8n-seg western glacier',class_name='on_glacier_craters',region=label,source_raster=source,context_rasters=json.dumps(others),confidence=row['confidence'],source_px_x=gx-a if a is not None else None,source_px_y=gy-b if b is not None else None,grid_x_px=gx,grid_y_px=gy,center_e=cx,center_n=cy,bbox_map=json.dumps([X0+x*PX,Y0-(y+h)*PX,X0+(x+w)*PX,Y0-y*PX]),bbox_grid_px=json.dumps([x,y,x+w,y+h]),area_px=area,area_map_m2=area*PX**2,equivalent_diameter_px=eq if reliable else None,equivalent_diameter_projected_m=eq*PX if reliable else None,fitted_circle_diameter_px=fit[0] if reliable else None,fitted_circle_diameter_projected_m=fit[0]*PX if reliable else None,circle_fit_RMSE_px=fit[1] if reliable else None,truncated=int(row['truncated']),window_boundary_touch=int(row['window_boundary_touch']),diameter_usable=int(reliable),quality_flags=';'.join(flags) or 'geometry_only_pass',interpretation='Unverified model candidate; map-projected diameters approximate, not confirmed geology.')
        add(layer,g,values);rows.append(values)
    layer.CommitTransaction();assert layer.GetFeatureCount()==len(rows)
    with (out/(label+'_measurements.csv')).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(schema));writer.writeheader();writer.writerows(rows)
    scores=np.array([r['confidence'] for r in rows]);eq=np.array([r['equivalent_diameter_px'] for r in rows if r['diameter_usable']])
    return dict(region=label,retained=len(rows),raw=dat['raw'],windows=dat['windows'],truncated=sum(r['truncated'] for r in rows),geometric_diameter_pass=len(eq),confidence_quantiles=np.quantile(scores,[0,.25,.5,.75,1]).tolist() if len(scores) else None,usable_equivalent_diameter_px_quantiles=np.quantile(eq,[0,.25,.5,.75,1]).tolist() if len(eq) else None,full_domain_coverage=dat['source_valid_pixels']==dat['total_glacier_pixels'])

summary=[export(label) for label in ('left_diagnostic','right_inference')]
ds=None;tmp.replace(gp)
(out/'CANDIDATE_MEASUREMENT_SUMMARY.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps(summary,indent=2))
