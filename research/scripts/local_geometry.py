"""Qualitative bounded-curve conditioning; frozen weights, explicitly different from L2.
Fix topology, endpoints and branch scales. Project denoised interior control points
within min(1 mm, 8% reference branch arc length), and sample all surface codes.
"""
import argparse,os,sys,json,time,hashlib,inspect
from pathlib import Path
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='4'
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'experiments/repr'))
import g5_sample as S5
import g4_sample as GS
import g5_guide as GG
import torch,numpy as np
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--gpu', required=True)
parser.add_argument('--cases', type=Path, required=True, help='JSON object mapping anatomy to a local Test case key')
parser.add_argument('--bank', type=Path, default=ROOT / 'outputs/repfix/gen/bank_R12s_B4/Test')
parser.add_argument('--out', type=Path, required=True)
args = parser.parse_args()
G4,G=S5.G4,S5.G;RN=G4.RN
dev=torch.device('cpu' if args.gpu == 'cpu' else 'cuda:0')
OUT=args.out;OUT.mkdir(parents=True,exist_ok=True)
B=args.bank
CASES=json.loads(args.cases.read_text())
ck=ROOT/'outputs/repfix/gen/train/TA03/best.pt';gen=S5.load_generator('g7_gen',ck,dev);surf=GS.Surf('R12s_B4',dev);guards=GS.Guards();orig_r=surf.rasterise;surf.rasterise=lambda *a,**kw:orig_r(*a,**dict(kw,chunk=32768))
knobs={'eta':1,'guide_w':12.,'guide':'geo','g_m':3.,'g_kappa':10.,'g_npts':12,'geo_anat':['airway','pulmonary','liver']}
# Copy the frozen sampler into a new local function, inserting projection only
# after its clipping/known-value restoration and at its final output.
src=inspect.getsource(GG.make_ddim)
assert src.count('def make_ddim(GD, w):')==1 and src.count('            # ★ guidance ended')==1
src=src.replace('def make_ddim(GD, w):','def make_local_ddim(GD, w, project):').replace('            # ★ guidance ended','            x0 = project(x0) * m\n            # ★ guidance end').replace('        with torch.no_grad():\n            Pf, nf = penalty(dec, b, x)','        x = project(x) * m\n        with torch.no_grad():\n            Pf, nf = penalty(dec, b, x)')
ns={};exec(src,GG.__dict__,ns);local_factory=ns['make_local_ddim'];orig_factory=GG.make_ddim
(OUT/'projected_sampler_source.py').write_text(src)
meta={'purpose':'Additional qualitative local-geometry illustration, not original L2 and excluded from quantitative statistics','cases':CASES,'generator':gen.info(),'surface_checkpoint_sha256':surf.sha,'knobs':knobs,'steps':50,'condition':'topology, root pose, all branch endpoints, branch scales, and bounded interior curve neighborhood','interior_control_point_bound':'min(1 mm, 0.08 * reference branch arc length)','surface_codes':'all sampled','seed_policy':'one fixed original seed per input; no candidate selection','device':str(dev),'script_sha256':S5.sha(__file__),'time':time.strftime('%F %T')}
(OUT/'protocol.json').write_text(json.dumps(meta,indent=2));va=G.by_anat('Test',allow_test=True)
for an,u in CASES.items():
 sid=f'distinct_local_{an}'
 if (OUT/'u_sample/masks'/f'{sid}.npz').exists():continue
 bt=G4.GB.load_tree(B/f'{u}.npz');tp=S5.topo_arrays(bt['nchild']);assert np.array_equal(tp['par'],bt['par']) and np.array_equal(tp['order'],bt['order'])
 # Decode the reference in its own root frame; rigid pose does not change mm distances.
 zz=np.load(B/f'{u}.npz');par=zz['par'];sb=zz['sb'].astype(np.float64);ref=RN.decode(zz['z'],par,sb,an,'r12ns').reshape(-1,4,3);n=len(par);order=bt['order']
 t=np.linspace(0,1,65);basis=np.array([(1-t)**3,3*t*(1-t)**2,3*t*t*(1-t),t**3]).T;pts=np.einsum('tj,bjk->btk',basis,ref);length=np.linalg.norm(np.diff(pts,axis=1),axis=2).sum(1);bounds=np.minimum(1.,.08*length)
 stats=RN.stats()[an];mu=np.stack([np.array(stats['root' if p<0 else 'child']['mu']).reshape(4,3) for p in par])[order];sd=np.stack([np.array(stats['root' if p<0 else 'child']['sd']).reshape(4,3) for p in par])[order]
 as_t=lambda a:torch.as_tensor(a,dtype=torch.float64,device=dev)
 mean=as_t(gen.codec.mean);std=as_t(gen.codec.std);R=as_t(ref[order]);S=as_t(sb[order,None]);MU=as_t(mu);SD=as_t(sd);CAP=as_t(bounds[order,None]);RT=as_t(bt['tok']);
 def project(x):
  assert x.shape[0]==1 and x.shape[1]==n+1
  raw=x.double()*std+mean
  if gen.codec.tail=='asinh':raw[...,:12]=torch.sinh(raw[...,:12])
  z=raw[0,1:,:12].reshape(n,4,3)
  p2=R[:,3]+S*(MU[:,2]+SD[:,2]*z[:,2]);p1=p2+S*(MU[:,1]+SD[:,1]*z[:,1])
  def bound(p,refp):
   d=p-refp;return refp+d*torch.minimum(torch.ones_like(CAP),CAP/torch.linalg.vector_norm(d,dim=-1,keepdim=True).clamp_min(1e-12))
  p2=bound(p2,R[:,2]);p1=bound(p1,R[:,1]);q=torch.stack([(R[:,0]-p1)/S,(p1-p2)/S,(p2-R[:,3])/S],dim=1)
  out=raw.clone();out[0,1:,:9]=((q-MU[:,:3])/SD[:,:3]).reshape(n,9);out[0,1:,9:13]=RT[1:,9:13]
  if gen.codec.tail=='asinh':out[...,:12]=torch.asinh(out[...,:12])
  return (out-mean)/std
 em=G4.elem_mask(tp['n'],tp['droot'],gen.codec.D);refstd=gen.codec.fwd(bt['tok'])
 test=project(as_t(refstd)[None])[0].cpu().numpy();identity_err=float(np.abs(test[1:,:13]-refstd[1:,:13]).max());assert identity_err<1e-5,identity_err
 rep=G4.load_rep(u,'os2s2');i=va[an].index(u);it=S5.make_item(sid,an,bt['ds'],S5.seed_of('test',300,i,0),300,0,tp,S5.pose_of_rep(rep,'own'));it.update(uid=u,known_D=gen.codec.D)
 km=np.zeros_like(em);km[:,9:13]=em[:,9:13];it['known']={'tok':np.where(km,bt['tok'],0.),'mask':km}
 print('Sampling',sid,n,flush=True);start=time.time();GG.make_ddim=lambda GD,w:local_factory(GD,w,project)
 try:x=gen.sample([it],300,dict(knobs))[0]
 finally:GG.make_ddim=orig_factory
 tk=S5.to_stream(gen,it,x);geo=RN.decode(tk[:,:12],par,np.exp(tk[:,12]),an,'r12ns').reshape(n,4,3);err=np.linalg.norm(geo-ref,axis=2);epsend=float(err[:,[0,3]].max());epsctrl=float(err[:,1:3].max());boundex=float((err[:,1:3]-bounds[:,None]).max());scale_err=float(np.max(np.abs(np.exp(tk[:,12])-sb)));assert epsend<.003 and boundex<.003 and scale_err<1e-4,(epsend,boundex,scale_err)
 curve_disp=np.linalg.norm(np.einsum('tj,bjk->btk',basis,geo-ref),axis=2);assert curve_disp.max()<.753
 np.savez_compressed(OUT/f'{sid}_codes.npz',tokens=tk,standardized=x,par=par,reference_control_points=ref,generated_control_points=geo,interior_bound_mm=bounds)
 _,sp=G4.grid_of(u);r=GS.decode_case(surf,guards,sid,an,it['par'],{'sample':tk},rep,True,sp,u,None,OUT,4,clean=True)
 r.update(uid=u,seed=it['seed'],qualitative_only=True,sec=time.time()-start,endpoint_max_error_mm=epsend,interior_max_displacement_mm=epsctrl,curve_max_displacement_mm=float(curve_disp.max()),curve_mean_displacement_mm=float(curve_disp.mean()),scale_max_error_mm=scale_err,projection_identity_error=identity_err)
 with (OUT/'samples.jsonl').open('a') as f:f.write(json.dumps(r)+'\n')
 print('DONE',sid,round(r['sec'],1),'max curve displacement',r['curve_max_displacement_mm'],flush=True)
print('ALL_DONE',flush=True)
