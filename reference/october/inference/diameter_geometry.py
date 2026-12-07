"""Pixel-mask measurements and conservative cross-tile deduplication; no scale assumptions."""
import json,math
from pathlib import Path
import cv2
import numpy as np


def sparse_mask(mask,x=0,y=0,**extra):
    yy,xx=np.nonzero(mask)
    if not len(xx):return None
    a,b,c,d=int(xx.min()),int(yy.min()),int(xx.max()+1),int(yy.max()+1)
    arr=np.ascontiguousarray(mask[b:d,a:c],dtype=bool)
    return dict(x=int(x+a),y=int(y+b),w=c-a,h=d-b,area=int(arr.sum()),mask=arr,**extra)


def overlap(a,b):
    """Return geographic intersection over union and intersection over smaller mask area."""
    x,y=max(a['x'],b['x']),max(a['y'],b['y'])
    r,t=min(a['x']+a['w'],b['x']+b['w']),min(a['y']+a['h'],b['y']+b['h'])
    if r<=x or t<=y:return 0.,0.
    inter=int(np.count_nonzero(a['mask'][y-a['y']:t-a['y'],x-a['x']:r-a['x']] & b['mask'][y-b['y']:t-b['y'],x-b['x']:r-b['x']]))
    return inter/max(1,a['area']+b['area']-inter),inter/max(1,min(a['area'],b['area']))


def centroid(p):
    y,x=np.nonzero(p['mask'])
    return np.array([p['x']+x.mean()+.5,p['y']+y.mean()+.5])


def clipping(mask,x,y,image_width,image_height,valid=None):
    h,w=mask.shape
    tile=bool(mask[:2].any() or mask[-2:].any() or mask[:,:2].any() or mask[:,-2:].any())
    edge=bool((x==0 and mask[:,:2].any()) or (y==0 and mask[:2].any()) or
              (x+w>=image_width and mask[:,max(0,image_width-x-2):].any()) or
              (y+h>=image_height and mask[max(0,image_height-y-2):].any()))
    invalid=False
    if valid is not None and not valid.all():
        boundary=cv2.dilate((~valid).astype('uint8'),np.ones((3,3),np.uint8))>0
        invalid=bool((mask & boundary).any())
    return dict(tile_clipped=tile,image_edge_clipped=edge,invalid_boundary_clipped=invalid,
                clipped=bool(tile or edge or invalid))


def deduplicate(raw):
    """Retain one observed mask; never union fragments or use transitive clustering."""
    order=sorted(raw,key=lambda p:(p['clipped'],-p['score'],-p['area']))
    kept=[];decisions=[];ambiguous=[]
    for p in order:
        duplicate=None
        for q in kept:
            iou,ios=overlap(p,q)
            distance=float(np.linalg.norm(centroid(p)-centroid(q)))
            scale=max(2*math.sqrt(p['area']/math.pi),2*math.sqrt(q['area']/math.pi))
            close=distance<=.35*scale
            reason=None
            if close and iou>=.5:reason='mask_IoU_ge_0.5_and_center_consistency'
            elif close and ios>=.8 and (p['tile_clipped'] or q['tile_clipped']):
                reason='clipped_containment_IoS_ge_0.8_and_center_consistency'
            if reason:
                duplicate=q
                decisions.append(dict(suppressed=p['raw_id'],retained=q['raw_id'],reason=reason,
                                      mask_iou=iou,intersection_over_smaller=ios,center_distance_px=distance))
                break
            if close and .15<iou<.5:
                ambiguous.append(dict(raw_a=p['raw_id'],raw_b=q['raw_id'],mask_iou=iou,
                                      action='kept_separate_no_forced_merge'))
        if duplicate is None:kept.append(p)
    kept.sort(key=lambda p:(centroid(p)[1],centroid(p)[0]))
    for number,p in enumerate(kept,1):p['crater_number']=number
    return kept,dict(raw_predictions=len(raw),retained_unique_instances=len(kept),
        suppressed_predictions=len(decisions),decisions=decisions,ambiguous_overlaps=ambiguous,
        policy='prefer un-clipped then confidence; mask IoU >=.5 OR clipped containment >=.8, centroid distance <=.35 max equivalent diameter; no unions, no transitive merges')


def boundary_points(p):
    contours,_=cv2.findContours(p['mask'].astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
    if not contours:return np.empty((0,2)),0,0.
    main=max(contours,key=cv2.contourArea).reshape(-1,2).astype('float64')
    if len(main)<3:return main+np.array([p['x']+.5,p['y']+.5]),len(contours),0.
    closed=np.vstack([main,main[0]])
    lengths=np.linalg.norm(np.diff(closed,axis=0),axis=1)
    cumulative=np.r_[0,np.cumsum(lengths)];perimeter=float(cumulative[-1])
    if perimeter>0:
        positions=np.linspace(0,perimeter,min(512,max(32,int(perimeter))),endpoint=False)
        main=np.stack([np.interp(positions,cumulative,closed[:,i]) for i in range(2)],axis=1)
    return main+np.array([p['x']+.5,p['y']+.5]),len(contours),perimeter


def fit_circle(points):
    """Algebraic initialization followed by damped radial-residual least squares."""
    if len(points)<5:return None
    origin=points.mean(0);scale=max(1.,np.sqrt(((points-origin)**2).sum(1).mean()))
    v=(points-origin)/scale
    a=np.column_stack([2*v,np.ones(len(v))]);rhs=(v*v).sum(1)
    if np.linalg.matrix_rank(a)<3:return None
    solution=np.linalg.lstsq(a,rhs,rcond=None)[0]
    radius=np.sqrt(max(1e-12,solution[2]+solution[:2]@solution[:2]))
    params=np.r_[solution[:2],radius];damping=1e-3
    def residual(z):return np.linalg.norm(v-z[:2],axis=1)-z[2]
    for _ in range(60):
        diff=params[:2]-v;distance=np.maximum(np.linalg.norm(diff,axis=1),1e-12)
        r=distance-params[2];jac=np.column_stack([diff/distance[:,None],-np.ones(len(v))])
        step=np.linalg.solve(jac.T@jac+damping*np.eye(3),-jac.T@r)
        candidate=params+step
        if candidate[2]>0 and np.sum(residual(candidate)**2)<np.sum(r*r):
            params=candidate;damping=max(1e-9,damping/3)
            if np.linalg.norm(step)<1e-9:break
        else:damping=min(1e8,damping*10)
    center=origin+params[:2]*scale;radius=float(params[2]*scale)
    error=float(np.sqrt(np.mean(residual(params)**2))*scale)
    if not np.isfinite(np.r_[center,radius,error]).all():return None
    return dict(center_x_px=float(center[0]),center_y_px=float(center[1]),fitted_radius_px=radius,
                fitted_circle_diameter_px=2*radius,fitted_circle_error=error,
                fitted_circle_relative_rmse=error/max(radius,1e-12))


def measure(p,model_name,source_image):
    points,components,perimeter=boundary_points(p);c=centroid(p)
    row=dict(model_name=model_name,crater_number=p['crater_number'],confidence=p['score'],
        center_x_px=float(c[0]),center_y_px=float(c[1]),mask_centroid_x_px=float(c[0]),mask_centroid_y_px=float(c[1]),
        mask_area_px=p['area'],equivalent_diameter_px=2*math.sqrt(p['area']/math.pi),
        fitted_radius_px=None,fitted_circle_diameter_px=None,fitted_circle_error=None,
        fitted_circle_relative_rmse=None,major_axis_px=None,minor_axis_px=None,ellipse_angle_deg=None,
        clipped=p['clipped'],tile_clipped=p['tile_clipped'],image_edge_clipped=p['image_edge_clipped'],
        invalid_boundary_clipped=p['invalid_boundary_clipped'],source_image=str(source_image),
        raw_prediction_id=p['raw_id'],external_components=components,
        full_crater_diameter_reliable=False,fit_status='insufficient_boundary',
        pixel_coordinate_convention='x right, y down; pixel centers at integer +0.5')
    circle=fit_circle(points)
    if circle:row.update(circle);row['fit_status']='radial_least_squares'
    if len(points)>=5:
        try:
            _,axes,angle=cv2.fitEllipse(points.astype('float32').reshape(-1,1,2))
            major,minor=max(axes),min(axes)
            row.update(major_axis_px=float(major),minor_axis_px=float(minor),
                       ellipse_angle_deg=float((angle+(90 if axes[0]<axes[1] else 0))%180))
        except cv2.error:row['ellipse_fit_failed']=True
    row['circle_poor_approximation']=bool(circle and (circle['fitted_circle_relative_rmse']>.1 or
        (row['minor_axis_px'] and row['major_axis_px']/row['minor_axis_px']>1.5)))
    row['full_crater_diameter_reliable']=bool(circle and not p['clipped'] and components==1)
    row['reliability_note']='complete_mask_geometry_only_not_independent_crater_verification' if row['full_crater_diameter_reliable'] else 'incomplete_or_disconnected_mask_do_not_treat_as_reliable_full_diameter'
    return row


def save_predictions(directory,predictions):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    metadata=[]
    for p in predictions:
        filename=p['raw_id']+'.npz'
        np.savez_compressed(directory/filename,packed=np.packbits(p['mask'].reshape(-1)),shape=np.array(p['mask'].shape),xy=np.array([p['x'],p['y']]))
        value={k:(v.tolist() if isinstance(v,np.ndarray) else v) for k,v in p.items() if k!='mask'}
        value['mask_file']=filename;metadata.append(value)
    (directory/'predictions.json').write_text(json.dumps(metadata,indent=2,allow_nan=False)+'\n')


def load_predictions(directory):
    directory=Path(directory);out=[]
    for p in json.loads((directory/'predictions.json').read_text()):
        with np.load(directory/p['mask_file'],allow_pickle=False) as d:
            shape=tuple(map(int,d['shape']));p['mask']=np.unpackbits(d['packed'],count=int(np.prod(shape))).reshape(shape).astype(bool)
        out.append(p)
    return out
