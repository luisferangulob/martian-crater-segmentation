"""Estimate matched-mask diameters using an ellipsoid area correction on the CTX grid."""
import sys,math,json
from pathlib import Path
import numpy as np
import job as j
root=Path(sys.argv[1]);model,ck=j.g.load_model(root/'best.pt','cuda:0');model.eval();ds=j.Data('val');pred=[];gt={}
for k,r in enumerate(ds.records):
 it=ds[k];x,y,*_=r['window']
 for t in j.truth(it,r):gt[t['id']]=t
 pred.extend(j.g.geo(p,x,y) for p in j.g.predictions(model,it,.25))
pred=j.mask_nms(pred);truth=list(gt.values());used=set();rows=[]
R=3396190.;a=3396000.;f=1/169.8;e2=f*(2-f);PX=j.manifest['native_m_per_pixel'];Y0=j.manifest['origin'][1]
for p in pred:
 q,k=max(((j.mask_iou(p,t),k) for k,t in enumerate(truth) if k not in used),default=(0,None))
 if q<.5:continue
 used.add(k);t=truth[k];yy,xx=np.nonzero(p['mask']);latitude=(Y0-(p['y']+yy+.5)*PX)/R
 jac=(a/R)**2*(1-e2)*np.cos(latitude)/(1-e2*np.sin(latitude)**2)**2
 area=float(jac.sum()*PX**2);d=2*math.sqrt(area/math.pi);ref=t['diam_km']*1000
 rows.append(dict(source_id=t['id'],mask_iou=q,confidence=p['score'],source_diameter_m=ref,predicted_surface_equivalent_diameter_m=d,error_m=d-ref,relative_error=(d-ref)/ref,matched_at_conf025_iou05=True))
per_crater=[]
for k,t in enumerate(truth):
 best=max(((j.mask_iou(p,t),p['score']) for p in pred),default=(0,0))
 per_crater.append(dict(source_id=t['id'],source_diameter_m=t['diam_km']*1000,matched=k in used,best_mask_iou_conf025=best[0],confidence_at_best_iou=best[1]))
out=dict(per_crater=per_crater,method='Pixel area sum on supplied source Mars ellipsoid a3396000 rf169.8, using CTX EQC geographic coordinates. Analytic differential area per pixel at center; not uncorrected map metres. Equivalent footprint diameter, not independently certified rim diameter.',matches=rows,mean_error_m=float(np.mean([r['error_m'] for r in rows])) if rows else None,MAE_m=float(np.mean([abs(r['error_m']) for r in rows])) if rows else None,RMSE_m=float(np.sqrt(np.mean([r['error_m']**2 for r in rows]))) if rows else None,limitations='Matched objects only; confidence.25maskIoU.5; pixel discretization and catalog footprints constrain accuracy, does not evaluate missed diameters.')
(root/'DIAMETER_VALIDATION.json').write_text(json.dumps(out,indent=2))
print('Measured validation diameters:',len(rows),flush=True)
