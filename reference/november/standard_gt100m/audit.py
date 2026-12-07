import pathlib,hashlib,collections,json,math,sys
import os
import numpy as np
from osgeo import ogr,osr
from pyproj import CRS,Transformer
root=pathlib.Path(sys.argv[1]);old=pathlib.Path(os.environ['MARS_PRIOR_RUN'])
from gis_windows import features,union_all,PX,K,Sources
v=ogr.Open(str(old/'reports/source_geometry_audit.gpkg'))
ldas={r['properties']['Area_Name']:g for _,g,r in features(v,'preliminary_units_v2_d') if r['properties']['Area_Name'].startswith('LDA ')}
west=union_all([ldas['LDA 1'],ldas['LDA 2']]);east=ldas['LDA 3'];assert not west.Intersects(east)
ds=ogr.Open(str(root/'source/test1oct_CRATER.shp'));l=ds.GetLayer();crs=CRS(l.GetSpatialRef().ExportToWkt());tr=Transformer.from_crs(crs,crs.geodetic_crs,always_xy=True);geod=crs.get_geod()
def mapg(g):
 out=g.Clone()
 def walk(q):
  if q.GetGeometryCount():
   for j in range(q.GetGeometryCount()):walk(q.GetGeometryRef(j))
  else:
   for j in range(q.GetPointCount()):
    lon,lat=tr.transform(*q.GetPoint_2D(j));q.SetPoint_2D(j,lon*K,lat*K)
 walk(out);return out
def area(g):
 if g.GetGeometryName()=='MULTIPOLYGON':return sum(area(q) for q in g)
 a=0
 for j,ring in enumerate(g):
  pts=[tr.transform(*ring.GetPoint_2D(i)) for i in range(ring.GetPointCount())]
  z=abs(geod.polygon_area_perimeter(*zip(*pts))[0]);a+=z if j==0 else -z
 return a
cnt=collections.Counter();records=[];ratios=[];shapes=[]
for f in l:
 r=f.items();g=f.GetGeometryRef().Clone();eq=mapg(g);d=r['Diam_km']
 tag=r['tag'];valid=d is not None and math.isfinite(d) and d>0
 std=tag=='standard';big=valid and d>.1;eligible=std and big
 fw=eq.Intersection(west).GetArea()/eq.GetArea();fe=eq.Intersection(east).GetArea()/eq.GetArea()
 region='west' if fw>=1-1e-6 else 'east' if fe>=1-1e-6 else 'boundary' if fw>0 or fe>0 else 'outside'
 cnt['total']+=1;cnt['standard']+=std;cnt['not_standard']+=not std;cnt['diam_le_100m']+=valid and d<=.1;cnt['diam_exactly_100m']+=valid and d==.1;cnt['both_exclusions']+=(not std) and valid and d<=.1;cnt['eligible']+=eligible;cnt['invalid_diameter']+=not valid
 if eligible:cnt['eligible_'+region]+=1
 deq=2*math.sqrt(area(g)/math.pi)
 if valid:ratios.append(deq/(d*1000))
 lon,lat=tr.transform(*g.Centroid().GetPoint_2D())
 row=dict(fid=f.GetFID(),properties=r,source_valid=bool(g.IsValid()),geometry=g.GetGeometryName(),geodesic_area_equivalent_m=deq,diameter_ratio=deq/(d*1000) if valid else None,eligible=eligible,region=region,west_fraction=fw,east_fraction=fe,coordinate_attribute_offset_degrees=[lon-r['x_coord'],lat-r['y_coord']],native_bbox_px=[(eq.GetEnvelope()[1]-eq.GetEnvelope()[0])/PX,(eq.GetEnvelope()[3]-eq.GetEnvelope()[2])/PX])
 records.append(row);shapes.append((eq,row))
src=Sources(old)
report=dict(fields=[(l.GetLayerDefn().GetFieldDefn(i).GetName(),l.GetLayerDefn().GetFieldDefn(i).GetTypeName()) for i in range(l.GetLayerDefn().GetFieldCount())],crs=crs.to_wkt(),counts=dict(cnt),classification_values=dict(collections.Counter(r['properties']['tag'] for r in records)),class_values=dict(collections.Counter(r['properties']['class'] for r in records)),records=records,source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (root/'source').iterdir() if p.is_file()},diameter_geometry_ratio_quantiles=np.quantile(ratios,[0,.25,.5,.75,1]).tolist(),eligible_west_bbox_quantiles=np.quantile([max(r['native_bbox_px']) for r in records if r['eligible'] and r['region']=='west'],[0,.25,.5,.75,1]).tolist(),diameter_method='Supplied Diam_km * 1000; strict >100m. Geodesic footprint-equivalent diameters are a consistency check, not substituted labels.',qgis_colors='No styling supplied; blue/red interpretation unverified.',old_count=len(features(v,'test1oct_CRATER')),old_shape_sha256=hashlib.sha256((old/'source_discovery/vectors/test1oct_CRATER.shp').read_bytes()).hexdigest())
(root/'ATTRIBUTE_GEOGRAPHY_AUDIT.json').write_text(json.dumps(report,indent=2)+'\n')
gp=root/'eligible_and_excluded.gpkg';out=ogr.GetDriverByName('GPKG').CreateDataSource(str(gp));srs=osr.SpatialReference(wkt=src.crs)
for name,subset in [('eligible_standard_gt100m',[(g,r) for g,r in shapes if r['eligible']]),('excluded',[(g,r) for g,r in shapes if not r['eligible']]),('glaciers',[(west,dict(fid=1,region='west',properties={})),(east,dict(fid=3,region='east',properties={}))])]:
 layer=out.CreateLayer(name,srs,ogr.wkbUnknown)
 for key,typ in [('src_fid',ogr.OFTInteger),('region',ogr.OFTString),('tag',ogr.OFTString),('Diam_km',ogr.OFTReal),('details',ogr.OFTString)]:layer.CreateField(ogr.FieldDefn(key,typ))
 for g,r in subset:
  f=ogr.Feature(layer.GetLayerDefn());f.SetField('src_fid',r['fid']);f.SetField('region',r['region']);f.SetField('tag',r['properties'].get('tag',''));f.SetField('Diam_km',r['properties'].get('Diam_km',0));f.SetField('details',json.dumps(r));f.SetGeometry(g);layer.CreateFeature(f)
out=None
import csv
with (root/'filtered_craters.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=['source_fid','tag','Diam_km','region','west_fraction','east_fraction']);w.writeheader()
 for r in records:
  if r['eligible']:w.writerow(dict(source_fid=r['fid'],tag=r['properties']['tag'],Diam_km=r['properties']['Diam_km'],region=r['region'],west_fraction=r['west_fraction'],east_fraction=r['east_fraction']))
print(json.dumps({k:v for k,v in report.items() if k not in ['records','crs']},indent=2),flush=True)
