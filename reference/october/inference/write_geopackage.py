"""Use existing system GDAL/OGR to store contour geometries in the source Mars CRS."""
import json,sys
from pathlib import Path
from osgeo import ogr,osr

root=Path(sys.argv[1]);source=root/'predicted_contours_projected.geojson'
data=json.loads(source.read_text());path=root/'predicted_contours.gpkg'
if path.exists():raise FileExistsError('Refusing to overwrite GeoPackage '+str(path))
srs=osr.SpatialReference();srs.ImportFromWkt(data['coordinate_reference_system']);srs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
ds=ogr.GetDriverByName('GPKG').CreateDataSource(str(path));layers={}
fields={'crater_id':ogr.OFTString,'crop_id':ogr.OFTString,'source_mosaic':ogr.OFTString,
 'model_name':ogr.OFTString,'protocol':ogr.OFTString,'confidence':ogr.OFTReal,
 'equivalent_diameter_projected_m':ogr.OFTReal,'fitted_diameter_projected_m':ogr.OFTReal,
 'clipped':ogr.OFTInteger,'matched_catalog_id':ogr.OFTInteger,'catalog_diameter_m':ogr.OFTReal,
 'geography':ogr.OFTString,'authoritative_binary_mask':ogr.OFTString}
for item in data['features']:
 props=item['properties'];key=props['protocol']+'_'+props['model_name']
 if key not in layers:
  layer=ds.CreateLayer(key,srs=srs,geom_type=ogr.wkbMultiPolygon)
  for name,kind in fields.items():layer.CreateField(ogr.FieldDefn(name,kind))
  layer.SetMetadataItem('GEOMETRY_NOTE',data['geometry_note']);layers[key]=layer
 layer=layers[key];feature=ogr.Feature(layer.GetLayerDefn())
 for name,kind in fields.items():
  value=props.get(name)
  if value is not None:feature.SetField(name,int(value) if isinstance(value,bool) else value)
 if item['geometry'] is not None:feature.SetGeometry(ogr.CreateGeometryFromJson(json.dumps(item['geometry'])))
 if layer.CreateFeature(feature)!=0:raise RuntimeError('GeoPackage feature write failed')
 feature=None
ds=None
check=ogr.Open(str(path));counts={check.GetLayer(i).GetName():check.GetLayer(i).GetFeatureCount() for i in range(check.GetLayerCount())}
if sum(counts.values())!=len(data['features']):raise RuntimeError('GeoPackage feature count mismatch')
(root/'GEOPACKAGE_VALIDATION.json').write_text(json.dumps(dict(status='passed',features=sum(counts.values()),layers=counts,
 crs_wkt=srs.ExportToWkt(),coordinate_units='Mars projected metres',binary_masks_authoritative=True),indent=2)+'\n')
print('GeoPackage validated',counts)
