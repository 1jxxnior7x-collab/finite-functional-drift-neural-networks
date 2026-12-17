import os, time, json, hashlib, zipfile
from pathlib import Path
import numpy as np, pandas as pd, torch
from torch import nn
from torch.func import functional_call, jacrev
from sklearn.datasets import load_digits, load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

OUT=Path(__file__).resolve().parent / 'results_4e'; OUT.mkdir(exist_ok=True)
torch.set_num_threads(1); DT=torch.float64
DATA=['digits','breast_cancer']; ACT=['tanh','gelu','relu']; SPLITS=[0,1]
class Net(nn.Module):
 def __init__(self,di,do,a):
  super().__init__(); self.l1=nn.Linear(di,8); self.l2=nn.Linear(8,8); self.l3=nn.Linear(8,do); self.a=a
 def act(self,x): return torch.tanh(x) if self.a=='tanh' else (torch.nn.functional.gelu(x) if self.a=='gelu' else torch.relu(x))
 def forward(self,x): return self.l3(self.act(self.l2(self.act(self.l1(x)))))
def split_data(name,split):
 d=load_digits() if name=='digits' else load_breast_cancer(); X=d.data.astype(float); y=d.target.astype(int)
 seeds=[(4501,4502,4503),(5501,5502,5503)][split]
 Xtr,Xtmp,ytr,ytmp=train_test_split(X,y,test_size=.4,random_state=seeds[0],stratify=y)
 Xp,Xtmp2,yp,ytmp2=train_test_split(Xtmp,ytmp,test_size=.5,random_state=seeds[1],stratify=ytmp)
 Xc,Xt,yc,yt=train_test_split(Xtmp2,ytmp2,test_size=.5,random_state=seeds[2],stratify=ytmp2)
 sc=StandardScaler().fit(Xtr)
 return (sc.transform(Xtr),ytr),(sc.transform(Xp),yp),(sc.transform(Xc),yc),(sc.transform(Xt),yt),(10 if name=='digits' else 2)
def flat(m):
 names=[]; shapes=[]; sizes=[]; vals=[]
 for n,p in m.named_parameters(): names.append(n); shapes.append(tuple(p.shape)); sizes.append(p.numel()); vals.append(p.detach().reshape(-1))
 return names,shapes,sizes,torch.cat(vals).to(DT)
def unflat(v,names,shapes,sizes):
 d={}; k=0
 for n,s,z in zip(names,shapes,sizes): d[n]=v[k:k+z].reshape(s); k+=z
 return d
def unit(v): return v/(torch.linalg.vector_norm(v)+1e-30)
def rms(v): return torch.mean(v*v).sqrt().item()
def haar(k,rng):
 A=rng.normal(size=(k,k)); Q,R=np.linalg.qr(A); Q=Q@np.diag(np.sign(np.diag(R))); return Q

def main():
 rows=[]; diagnostics=[]; t0=time.time(); count=0
 for split in SPLITS:
  for ds in DATA:
   tr,pp,cc,tt,do=split_data(ds,split)
   Xtr=torch.tensor(tr[0],dtype=DT); ytr=torch.tensor(tr[1],dtype=torch.long)
   Xpool=pp[0]; Xcal=torch.tensor(cc[0],dtype=DT); Xtest=torch.tensor(tt[0],dtype=DT)
   for ai,a in enumerate(ACT):
    for mi in range(10):
     seed=(51000 if ds=='digits' else 61000)+(0 if a=='tanh' else 1000 if a=='gelu' else 2000)+mi+split*100000
     torch.manual_seed(seed); np.random.seed(seed)
     m=Net(Xtr.shape[1],do,a).to(dtype=DT); opt=torch.optim.Adam(m.parameters(),lr=.01)
     for ep in range(55):
      opt.zero_grad(); loss=nn.functional.cross_entropy(m(Xtr),ytr); loss.backward(); opt.step()
     names,shapes,sizes,p0=flat(m)
     def f(p,x): return functional_call(m,unflat(p,names,shapes,sizes),(x,))
     fcal=f(p0,Xcal).detach(); ftest=f(p0,Xtest).detach()
     rg=np.random.default_rng(seed+777)
     ix=rg.choice(len(Xpool),size=min(60,len(Xpool)),replace=False); Xp=torch.tensor(Xpool[ix],dtype=DT)
     J=jacrev(lambda p:f(p,Xp))(p0).reshape(-1,p0.numel()).detach().numpy()
     U,sv,Vh=np.linalg.svd(J,full_matrices=True); rank=int((sv>sv[0]*1e-8).sum()); N=Vh[rank:,:]
     B=Vh[-8:,:]
     # Original basis candidate pool; eight random orthogonal rotations, each with eight basis columns.
     def score(v):
      vals=[rms(f(p0+s*.1*v,Xcal)-fcal) for s in (-1,1)]
      return float(np.mean(np.square(vals)))
     orig=[torch.tensor(B[i],dtype=DT) for i in range(8)]
     orig_scores=[score(v) for v in orig]; oi=int(np.argmin(orig_scores)); vo=orig[oi]
     odrift=np.mean([rms(f(p0+s*.1*vo,Xtest)-ftest) for s in (-1,1)])
     rows.append(dict(split=split,dataset=ds,activation=a,model=mi,seed=seed,family='original_svd_basis',rotation=-1,selected=oi,calibration_score=orig_scores[oi],test_drift=odrift,probe_rank=rank,nullity=len(N),probe_rows=J.shape[0]))
     # Rotated basis family: for each of 8 independent Haar rotations, select one of its 8 columns by calibration.
     for ri in range(8):
      rr=np.random.default_rng(seed+ri*99991+123); Q=haar(8,rr); RB=Q@B
      cand=[torch.tensor(RB[i],dtype=DT) for i in range(8)]
      scs=[score(v) for v in cand]; ci=int(np.argmin(scs)); v=cand[ci]
      td=np.mean([rms(f(p0+s*.1*v,Xtest)-ftest) for s in (-1,1)])
      rows.append(dict(split=split,dataset=ds,activation=a,model=mi,seed=seed,family='random_rotated_basis',rotation=ri,selected=ci,calibration_score=scs[ci],test_drift=td,probe_rank=rank,nullity=len(N),probe_rows=J.shape[0]))
     # Same-subspace random combinations, same pool size eight, same calibration selection.
     rng=np.random.default_rng(seed+991); comb=[]
     for k in range(8):
      c=rng.normal(size=8); comb.append(torch.tensor(unit(torch.tensor(c@B,dtype=DT)),dtype=DT))
     cs=[score(v) for v in comb]; ci=int(np.argmin(cs)); v=comb[ci]
     td=np.mean([rms(f(p0+s*.1*v,Xtest)-ftest) for s in (-1,1)])
     rows.append(dict(split=split,dataset=ds,activation=a,model=mi,seed=seed,family='random_subspace_combinations',rotation=-1,selected=ci,calibration_score=cs[ci],test_drift=td,probe_rank=rank,nullity=len(N),probe_rows=J.shape[0]))
     # Random nullspace family, if nonempty.
     if len(N):
      rng=np.random.default_rng(seed+992); cand=[]
      for k in range(8): cand.append(torch.tensor(unit(torch.tensor(rng.normal(size=len(N))@N,dtype=DT)),dtype=DT))
      cs=[score(v) for v in cand]; ci=int(np.argmin(cs)); v=cand[ci]
      td=np.mean([rms(f(p0+s*.1*v,Xtest)-ftest) for s in (-1,1)])
      rows.append(dict(split=split,dataset=ds,activation=a,model=mi,seed=seed,family='random_nullspace',rotation=-1,selected=ci,calibration_score=cs[ci],test_drift=td,probe_rank=rank,nullity=len(N),probe_rows=J.shape[0]))
     diagnostics.append(dict(split=split,dataset=ds,activation=a,model=mi,seed=seed,rank=rank,nullity=len(N),smallest_sv=float(sv[-1]),largest_sv=float(sv[0]),test_n=len(Xtest)))
     count+=1; print(f'{count}/120 split={split} {ds}/{a}/{mi+1} elapsed={time.time()-t0:.1f}s',flush=True)
 pd.DataFrame(rows).to_csv(OUT/'rotation_candidate_results.csv',index=False)
 pd.DataFrame(diagnostics).to_csv(OUT/'model_diagnostics.csv',index=False)
 R=pd.DataFrame(rows)
 # Model-level comparison: original SVD basis selected drift vs mean selected drift across eight random rotations.
 rot=R[R.family=='random_rotated_basis'].groupby(['split','dataset','activation','model','seed']).test_drift.mean().rename('rotated_mean').reset_index()
 orig=R[R.family=='original_svd_basis'][['split','dataset','activation','model','seed','test_drift']].rename(columns={'test_drift':'original'} )
 M=orig.merge(rot,on=['split','dataset','activation','model','seed']); M['log_ratio']=np.log(np.maximum(M.original,1e-15)/np.maximum(M.rotated_mean,1e-15))
 summ=[]
 for keys,g in M.groupby(['split','dataset','activation']):
  x=g.log_ratio.to_numpy(); rng=np.random.default_rng(20261213+len(summ)); b=np.mean(x[rng.integers(0,len(x),(30000,len(x)))],axis=1)
  summ.append(dict(split=keys[0],dataset=keys[1],activation=keys[2],models=len(x),original_wins=int((x<0).sum()),geomean_ratio=float(np.exp(x.mean())),ci_low=float(np.exp(np.quantile(b,.025))),ci_high=float(np.exp(np.quantile(b,.975)))))
 S=pd.DataFrame(summ); S.to_csv(OUT/'original_vs_rotated_summary.csv',index=False)
 # Combined splits, still paired at model level within split-trained models.
 summ=[]
 for keys,g in M.groupby(['dataset','activation']):
  x=g.log_ratio.to_numpy(); rng=np.random.default_rng(20261213+len(summ)); b=np.mean(x[rng.integers(0,len(x),(30000,len(x)))],axis=1)
  summ.append(dict(dataset=keys[0],activation=keys[1],models=len(x),original_wins=int((x<0).sum()),geomean_ratio=float(np.exp(x.mean())),ci_low=float(np.exp(np.quantile(b,.025))),ci_high=float(np.exp(np.quantile(b,.975))))
 pd.DataFrame(summ).to_csv(OUT/'combined_split_summary.csv',index=False)
 # Contrasts to random combinations.
 comb=R[R.family=='random_subspace_combinations'][['split','dataset','activation','model','seed','test_drift']].rename(columns={'test_drift':'combination'})
 X=orig.merge(comb,on=['split','dataset','activation','model','seed']); X['log_ratio']=np.log(np.maximum(X.original,1e-15)/np.maximum(X.combination,1e-15))
 out=[]
 for keys,g in X.groupby(['split','dataset','activation']):
  x=g.log_ratio.to_numpy(); out.append(dict(split=keys[0],dataset=keys[1],activation=keys[2],models=len(x),original_wins=int((x<0).sum()),geomean_ratio=float(np.exp(x.mean()))))
 pd.DataFrame(out).to_csv(OUT/'original_vs_combinations.csv',index=False)
 report='''# Experiment 4E — Two-split randomized-basis orientation study\n\n## Execution\nCompleted 120 independently trained models: 2 data splits × 2 datasets × 3 activations × 10 seeds. Each model used a 60-example probe set, a separate calibration set, and a separate test set. All directions were unit-normalized in parameter space. Calibration selected the best of eight candidates in each family using the mean squared calibration RMS drift at t=−0.1 and +0.1.\n\n## Critical comparison\nThe original eight SVD basis vectors were compared with eight independently Haar-rotated orthonormal bases. For each rotated basis, calibration selected the best of its eight columns. Eight independent rotations were generated per model. The reported rotated comparator is the mean held-out drift of the eight independently selected rotated bases.\n\n## Results\n\n'''
 report+='### Original SVD basis versus random rotations (per split)\n\n'+S.to_markdown(index=False,floatfmt='.4g')+'\n\n'
 report+='### Combined split summaries\n\n'+pd.read_csv(OUT/'combined_split_summary.csv').to_markdown(index=False,floatfmt='.4g')+'\n\n'
 report+='### Original SVD basis versus random combinations in the same subspace\n\n'+pd.read_csv(OUT/'original_vs_combinations.csv').to_markdown(index=False,floatfmt='.4g')+'\n\n'
 report+='## Interpretation limits\n\n- This is a focused mechanism study, not a full replication of all Experiment 4D conditions. It uses one probe size (60), one displacement magnitude (±0.1), and 10 independently trained models per split/dataset/activation cell.\n- The model is the inferential unit; eight rotated bases are repeated within-model measurements, not independent models.\n- The random-rotation comparator averages eight independently calibration-selected rotated bases. The original basis has one calibration-selected basis. This tests the expected performance of a random orientation, not a matched distribution of orientation-level minima.\n- A basis rotation changes its coordinate axes but not the subspace. This directly tests whether the original SVD axes are unusually useful relative to random orthonormal axes in the same subspace.\n- Nullspace directions are numerical under the 1e-8 relative singular-value cutoff.\n- No population or continuous-path guarantee is claimed.\n'''
 (OUT/'REPORT.md').write_text(report)
 sums=[]
 for f in sorted(OUT.iterdir()):
  if f.is_file() and f.name!='SHA256SUMS.txt': sums.append(hashlib.sha256(f.read_bytes()).hexdigest()+'  '+f.name)
 (OUT/'SHA256SUMS.txt').write_text('\n'.join(sums)+'\n')
 z=Path('/mnt/data/experiment4e_rotation.zip')
 with zipfile.ZipFile(z,'w',zipfile.ZIP_DEFLATED) as zh:
  for f in sorted(OUT.iterdir()):
   if f.is_file(): zh.write(f,arcname='experiment4e_rotation/'+f.name)
 with zipfile.ZipFile(z) as zh: assert zh.testzip() is None
 print('DONE',z.stat().st_size,flush=True)
if __name__=='__main__': main()
