"""temporary: growth of guided modes and reflection of propagating waves against the absorber parameters (60 nm grid)"""
import json, itertools
from pathlib import Path
import numpy as np, torch
from concurrent.futures import ThreadPoolExecutor
import pml_modes as pm
torch.set_num_threads(2)
fit=json.load(open(Path(__file__).with_name("k0n0_60_0.42.json"))); k0,n0,dt=fit["k0"],fit["n0"],fit["dt"]
def cpml(nz,d,smax,amax,const,order=3):
    def c(pos):
        dep=np.maximum(np.maximum(d-pos,pos-(nz-d)),0)/d
        sig=smax*dep**order; al=amax*(1 if const else (1-dep))*(dep>0)
        b=np.exp(-(sig+al)*dt); a=np.where(sig>0,sig/(sig+al+1e-30)*(b-1),0)
        return torch.tensor(b),torch.tensor(a)
    return (*c(np.arange(nz+1.)),*c(np.arange(nz)+.5))
GAP=9   # cells between layer and absorber, as in the solver (18 planes below, of which 8 absorber -> 10; 18 above)
def slab(d,t,sub,n): return np.r_[np.full(d+GAP,sub),np.full(t,n**2),np.ones(GAP+d)]
MED=[(6,2.085,3.48),(2,2.085,3.48),(6,1.,3.48),(3,1.,3.48),(8,1.,2.0),(16,2.085,3.48)]
Q=[(x,0.) for x in np.linspace(.1,1.5,12)]+[(x,x) for x in np.linspace(.1,1.1,8)]
def grow(p):
    r=[]
    for t,sub,n in MED:
        e=slab(p[0],t,sub,n); r.append(pm.growth(e,k0,n0,dt,cpml(len(e),*p),Q)[:2])
    return r
def field(eps,d,p,w,k,src,mon):
    nz=len(eps); M=pm.step_matrix(eps,k,0.,k0,n0,dt,cpml(nz,d,*p)).numpy(); b=np.zeros((len(M),2),complex); b[src,0]=1; b[nz+1+src,1]=1
    u=np.linalg.solve(np.exp(1j*w)*np.eye(len(M))-M,b); return np.array([u[mon,0],u[nz+1+mon,1]])
OM=[2*np.pi*60/l*dt for l in (450,800,1550)]; ANG=[0,45,70]
REF={}
def refl(p):
    out=[]
    for n in (1.,1.444):
        for w,a in itertools.product(OM,ANG):
            k=w/dt*n*np.sin(np.radians(a)); key=(n,w,a)
            if key not in REF:
                L=70; e=np.full(24+2*L,n**2); REF[key]=field(e,60,(1.2,.02,False),w,k,L+2,L+14)
            d=p[0]; e=np.full(24+2*d,n**2); r=REF[key]; out.append(np.abs(field(e,d,p[1:],w,k,d+2,d+14)-r).max()/np.abs(r).max())
    return max(out),np.mean(out)
P=[(8,3.2,.05,False)]+[(d,s,a,c) for d in (8,12) for s in (2.0,3.2) for a in (.15,.3,.6) for c in (False,True)]
refl(P[0])
def one(p):
    g=grow(p); return p,g,refl(p)
with ThreadPoolExecutor(8) as ex:
    for p,g,r in ex.map(one,P): print(p,"growth",max(g)[0].round(8),"per medium"," ".join(f"{x[0]:.0e}" for x in g),"| reflection max %.4f mean %.4f"%r,flush=True)
