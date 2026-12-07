"""Native CTX window extraction. GDAL/PyProj in system Python; no training."""
from pathlib import Path
import json,math,os
import numpy as np
from osgeo import gdal,ogr,osr
gdal.UseExceptions()
PX=4.999974485306295
K=3396190.*math.pi/180
X0=float(os.environ["MARS_CTX_ORIGIN_EASTING_M"])
Y0=float(os.environ["MARS_CTX_ORIGIN_NORTHING_M"])

def extent(g):
    a,b,c,d=g.GetEnvelope();return a,c,b,d

def indices(g):
    a,b,c,d=extent(g)
    return math.floor((a-X0)/PX),math.floor((Y0-d)/PX),math.ceil((c-X0)/PX),math.ceil((Y0-b)/PX)

def xy_bounds(win):
    x,y,w,h=win
    return X0+x*PX,Y0-(y+h)*PX,X0+(x+w)*PX,Y0-y*PX

def tile_poly(win):
    l,b,r,t=xy_bounds(win)
    return ogr.CreateGeometryFromWkt(f'POLYGON(({l} {b},{r} {b},{r} {t},{l} {t},{l} {b}))')

def centered(g,n):
    l,t,r,b=indices(g)
    return ((l+r-n)//2,(t+b-n)//2,n,n)

def normalize(img):
    return np.rint(np.clip((img.astype('float32')-27)/191,0,1)*255).astype('uint8')

def rasterize(shapes,win,crs):
    """Sample map geometry on native pixel centers using the north-up source affine."""
    x,y,w,h=win;mask=gdal.GetDriverByName('MEM').Create('',w,h,1,gdal.GDT_Byte)
    mask.SetGeoTransform((X0+x*PX,PX,0,Y0-y*PX,0,-PX));mask.SetProjection(crs)
    source=ogr.GetDriverByName('Memory').CreateDataSource('')
    srs=osr.SpatialReference(wkt=crs);srs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    layer=source.CreateLayer('rasterize',srs=srs,geom_type=ogr.wkbUnknown)
    for shape in shapes:
        f=ogr.Feature(layer.GetLayerDefn());f.SetGeometry(shape);layer.CreateFeature(f)
    gdal.RasterizeLayer(mask,[1],layer,burn_values=[1]);return mask.GetRasterBand(1).ReadAsArray().astype(bool)

def features(ds,name):
    return [(f.GetField('src_fid'),f.GetGeometryRef().Clone(),json.loads(f.GetField('description'))) for f in ds.GetLayerByName(name)]

def union_all(shapes):
    d=ogr.Geometry(ogr.wkbMultiPolygon)
    for g in shapes:
        if g.GetGeometryName()=='MULTIPOLYGON':
            for i in range(g.GetGeometryCount()):d.AddGeometry(g.GetGeometryRef(i))
        elif g.GetGeometryName()=='POLYGON':d.AddGeometry(g)
        else:raise ValueError(g.GetGeometryName())
    return d.UnionCascaded()

class Sources:
    def __init__(self,root):
        self.entries=[];self.crs=None
        for path in sorted((root/'source_discovery/rasters').glob('*.tif')):
            ds=gdal.Open(str(path));cx,p,r,cy,s,n=ds.GetGeoTransform()
            if r or s or abs(p-PX)>1e-6 or abs(n+PX)>1e-6 or ds.RasterCount!=1:raise ValueError(path)
            a=(cx-X0)/PX;b=(Y0-cy)/PX
            if max(abs(a-round(a)),abs(b-round(b)))>1e-5:raise ValueError((path,a,b))
            a,b=round(a),round(b);self.entries.append((path,ds,a,b,ds.RasterXSize,ds.RasterYSize))
            if self.crs is None:self.crs=ds.GetProjection()
            elif self.crs!=ds.GetProjection():
                from pyproj import CRS
                if not CRS(self.crs).equals(CRS(ds.GetProjection()),ignore_axis_order=True):raise ValueError('Raster CRS differs: '+str(path))
        if not self.entries:raise ValueError('No vetted native rasters')
    def read(self,win):
        x,y,w,h=win;im=np.zeros((h,w),np.uint8);v=np.zeros((h,w),bool);who=[]
        for p,ds,a,b,W,H in self.entries:
            xa,ya,xb,yb=max(x,a),max(y,b),min(x+w,a+W),min(y+h,b+H)
            if xa>=xb or ya>=yb:continue
            zz=(xa-a,ya-b,xb-xa,yb-ya);dst=np.s_[ya-y:yb-y,xa-x:xb-x]
            band=ds.GetRasterBand(1);z=band.ReadAsArray(*zz);valid=(band.GetMaskBand().ReadAsArray(*zz)>0)&(z!=0)
            assert z.dtype==np.uint8
            if np.any((im[dst]!=z)&v[dst]&valid):raise ValueError('Native source overlap disagrees: '+p.name)
            im[dst][valid]=z[valid];v[dst]|=valid
            who.append(dict(file=p.name,source_window=zz,valid_pixels=int(valid.sum())))
        return im,v,who
