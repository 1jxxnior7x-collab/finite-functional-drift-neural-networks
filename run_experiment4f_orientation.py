import os,time,hashlib,zipfile
from pathlib import Path
import numpy as np,pandas as pd,torch
from torch import nn
from torch.func import functional_call,jacrev,vmap
from sklearn.datasets import load_digits,load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

OUT=Path('/mnt/data/experiment4f_orientation'); OUT.mkdir(exist_ok=True)
torch.set_num_threads(1); DT=torch.float64
DATA=['digits','breast_cancer']; ACT=['tanh','gelu','relu']; SPLITS=[0,1]
TVALS=[0.025,0.05,0.1]; KVALS=[1,2,4,8,16,32,64,128]
N_CAND=128; N_SUBSETS=20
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
def rms_tensor(v): return torch.mean(v*v,dim=(1,2)).sqrt()
def main():
 cand_rows=[]; curve_rows=[]; diag_rows=[]; t0=time.time(); nmodel=0
 cpath=OUT/'orientation_candidate_results.csv'; qpath=OUT/'calibration_selection_curve.csv'; dpath=OUT/'model_orientation_diagnostics.csv'
 if cpath.exists(): cand_rows=pd.read_csv(cpath).to_dict('records')
 if qpath.exists(): curve_rows=pd.read_csv(qpath).to_dict('records')
 if dpath.exists(): diag_rows=pd.read_csv(dpath).to_dict('records')
 completed={(int(r['split']),r['dataset'],r['activation'],int(r['model'])) for r in diag_rows}
 for split in SPLITS:
  for ds in DATA:
   tr,pp,cc,tt,do=split_data(ds,split)
   Xtr=torch.tensor(tr[0],dtype=DT); ytr=torch.tensor(tr[1],dtype=torch.long)
   Xpool=pp[0]; Xcal=torch.tensor(cc[0],dtype=DT); Xtest=torch.tensor(tt[0],dtype=DT)
   for a in ACT:
    for mi in range(10):
     seed=(51000 if ds=='digits' else 61000)+(0 if a=='tanh' else 1000 if a=='gelu' else 2000)+mi+split*100000
     if (split,ds,a,mi) in completed:
      nmodel+=1; continue
     torch.manual_seed(seed); np.random.seed(seed)
     m=Net(Xtr.shape[1],do,a).to(dtype=DT); opt=torch.optim.Adam(m.parameters(),lr=.01)
     for ep in range(55):
      opt.zero_grad(); loss=nn.functional.cross_entropy(m(Xtr),ytr); loss.backward(); opt.step()
     names,shapes,sizes,p0=flat(m)
     def f(p,x): return functional_call(m,unflat(p,names,shapes,sizes),(x,))
     fcal=f(p0,Xcal).detach(); ftest=f(p0,Xtest).detach()
     rg=np.random.default_rng(seed+777); ix=rg.choice(len(Xpool),size=min(60,len(Xpool)),replace=False); Xp=torch.tensor(Xpool[ix],dtype=DT)
     J=jacrev(lambda p:f(p,Xp))(p0).reshape(-1,p0.numel()).detach().numpy()
     _,sv,Vh=np.linalg.svd(J,full_matrices=True); B=Vh[-8:,:]
     rng=np.random.default_rng(seed+404040)
     C=rng.normal(size=(N_CAND,8))
     C=C/np.linalg.norm(C,axis=1,keepdims=True)
     V=C@B
     cal=np.zeros((N_CAND,len(TVALS),2)); test=np.zeros_like(cal)
     # Vectorize candidate/path evaluations in bounded chunks to avoid Python-loop overhead.
     path_specs=[(ti,t,si,s) for ti,t in enumerate(TVALS) for si,s in enumerate((-1,1))]
     vmat=torch.tensor(V,dtype=DT)
     pbatch=torch.stack([p0+s*t*vmat for ti,t,si,s in path_specs],dim=1).reshape(-1,p0.numel())
     vmapped=lambda pb,x: vmap(lambda pp: functional_call(m,unflat(pp,names,shapes,sizes),(x,)))(pb)
     with torch.no_grad():
      for start in range(0,len(pbatch),32):
       end=min(start+32,len(pbatch)); ppb=pbatch[start:end]
       oc=vmapped(ppb,Xcal); ot=vmapped(ppb,Xtest)
       rc=((oc-fcal.unsqueeze(0))**2).mean(dim=(1,2)).sqrt().cpu().numpy()
       rt=((ot-ftest.unsqueeze(0))**2).mean(dim=(1,2)).sqrt().cpu().numpy()
       for j,flatidx in enumerate(range(start,end)):
        ci,pi=divmod(flatidx,len(path_specs)); ti,t,si,sgn=path_specs[pi]
        cal[ci,ti,si]=rc[j]; test[ci,ti,si]=rt[j]
     # Candidate score averages squared RMS over signed paths and magnitudes, consistent with a finite-drift calibration objective.
     cscore=np.mean(cal**2,axis=(1,2)); tscore=np.mean(test**2,axis=(1,2))
     for ci in range(N_CAND):
      row=dict(split=split,dataset=ds,activation=a,model=mi,seed=seed,candidate=ci,calibration_score=cscore[ci],test_score=tscore[ci],calibration_mean_rms=float(cal[ci].mean()),test_mean_rms=float(test[ci].mean()))
      for ti,t in enumerate(TVALS):
       row[f'cal_t{t:g}']=float(cal[ci,ti].mean()); row[f'test_t{t:g}']=float(test[ci,ti].mean())
      cand_rows.append(row)
     # Independent random subset draws for each K; selection based only on calibration scores.
     # K=128 always uses full pool; repeated draws at smaller K quantify candidate-pool Monte Carlo variation.
     for K in KVALS:
      for rep in range(N_SUBSETS):
       prng=np.random.default_rng(seed+900000+K*1000+rep)
       subset=prng.choice(N_CAND,size=K,replace=False)
       chosen=int(subset[np.argmin(cscore[subset])])
       curve_rows.append(dict(split=split,dataset=ds,activation=a,model=mi,seed=seed,K=K,repeat=rep,selected_candidate=chosen,calibration_score=float(cscore[chosen]),test_score=float(tscore[chosen]),test_mean_rms=float(np.mean(test[chosen]))))
     # Per-model candidate rank agreement and lower-tail distribution diagnostics.
     from scipy.stats import spearmanr
     rho=float(spearmanr(cscore,tscore).statistic)
     diag_rows.append(dict(split=split,dataset=ds,activation=a,model=mi,seed=seed,probe_rank=int((sv>sv[0]*1e-8).sum()),parameter_count=int(p0.numel()),nullity=int(p0.numel()-(sv>sv[0]*1e-8).sum()),subspace_is_within_numerical_null=bool(p0.numel()-(sv>sv[0]*1e-8).sum()>=8),probe_n=len(ix),test_n=len(Xtest),spearman_cal_test=rho,cal_q10=float(np.quantile(cscore,.1)),cal_median=float(np.median(cscore)),cal_q90=float(np.quantile(cscore,.9)),test_q10=float(np.quantile(tscore,.1)),test_median=float(np.median(tscore)),test_q90=float(np.quantile(tscore,.9)),test_best_observed=float(np.min(tscore))))
     nmodel+=1
     pd.DataFrame(cand_rows).to_csv(cpath,index=False); pd.DataFrame(curve_rows).to_csv(qpath,index=False); pd.DataFrame(diag_rows).to_csv(dpath,index=False)
     print(f'{nmodel}/120 {ds}/{a} split={split} elapsed={time.time()-t0:.1f}s',flush=True)
 # Persist raw data
 CDF=pd.DataFrame(cand_rows); QDF=pd.DataFrame(curve_rows); DDF=pd.DataFrame(diag_rows)
 CDF.to_csv(OUT/'orientation_candidate_results.csv',index=False); QDF.to_csv(OUT/'calibration_selection_curve.csv',index=False); DDF.to_csv(OUT/'model_orientation_diagnostics.csv',index=False)
 # Model-level summaries: average repeated subset draws within each model/K first.
 M=QDF.groupby(['split','dataset','activation','model','seed','K'],as_index=False).agg(calibration_score=('calibration_score','mean'),test_score=('test_score','mean'),test_mean_rms=('test_mean_rms','mean'))
 summ=[]
 for (ds,a,K),g in M.groupby(['dataset','activation','K']):
  x=g.test_score.to_numpy(); n=len(x); rng=np.random.default_rng(20261213+K+len(summ)); b=x[rng.integers(0,n,(20000,n))].mean(axis=1)
  cal=g.calibration_score.to_numpy();
  summ.append(dict(dataset=ds,activation=a,K=K,models=n,mean_selected_test_score=float(x.mean()),median_selected_test_score=float(np.median(x)),test_score_ci_low=float(np.quantile(b,.025)),test_score_ci_high=float(np.quantile(b,.975)),mean_selected_calibration_score=float(cal.mean())))
 S=pd.DataFrame(summ); S.to_csv(OUT/'selection_curve_summary.csv',index=False)
 # Compare K=1 to K=128 with paired model-level bootstrap; lower test score is better.
 piv=M.pivot_table(index=['split','dataset','activation','model','seed'],columns='K',values='test_score').reset_index(); diffs=[]
 for (ds,a),g in piv.groupby(['dataset','activation']):
  d=g[128].to_numpy()-g[1].to_numpy(); n=len(d); rng=np.random.default_rng(20261214+len(diffs)); b=d[rng.integers(0,n,(30000,n))].mean(axis=1)
  diffs.append(dict(dataset=ds,activation=a,models=n,mean_K128_minus_K1=float(d.mean()),ci_low=float(np.quantile(b,.025)),ci_high=float(np.quantile(b,.975)),K128_lower=int((d<0).sum()),K128_equal=int((d==0).sum())))
 pd.DataFrame(diffs).to_csv(OUT/'K128_vs_K1_paired.csv',index=False)
 # Calibration-to-test rank reliability, model as inferential unit.
 rel=[]
 for (ds,a),g in DDF.groupby(['dataset','activation']):
  x=g.spearman_cal_test.to_numpy(); n=len(x); rng=np.random.default_rng(20261215+len(rel)); b=x[rng.integers(0,n,(30000,n))].mean(axis=1)
  rel.append(dict(dataset=ds,activation=a,models=n,mean_model_spearman=float(x.mean()),median_model_spearman=float(np.median(x)),ci_low=float(np.quantile(b,.025)),ci_high=float(np.quantile(b,.975))))
 pd.DataFrame(rel).to_csv(OUT/'calibration_test_rank_reliability.csv',index=False)
 # Orientation spread and observed lower tail by condition, aggregated at model level then summarized.
 spread=[]
 for (ds,a),g in DDF.groupby(['dataset','activation']):
  for metric in ['cal_q10','cal_median','cal_q90','test_q10','test_median','test_q90','test_best_observed']:
   vals=g[metric].to_numpy(); spread.append(dict(dataset=ds,activation=a,metric=metric,models=len(vals),mean_across_model_values=float(vals.mean()),median_across_model_values=float(np.median(vals))))
 pd.DataFrame(spread).to_csv(OUT/'orientation_spread_summary.csv',index=False)
 # Report
 report='''# Experiment 4F — Finite-drift orientation landscapes and calibration transfer

## Design and execution

This focused study trained 120 models: two independent data splits × two datasets (Digits, Breast Cancer Wisconsin) × three activations (tanh, GELU, ReLU) × ten models per split/condition. Architecture, optimizer, training duration, preprocessing, and split construction follow Experiment 4E. For each model, a 60-example probe set defined an eight-dimensional subspace spanned by the eight smallest right singular vectors of the probe parameter-to-output Jacobian (direct float64 SVD; relative rank threshold 1e−8 for diagnostics).

Within that fixed subspace, 128 independent random unit orientations were sampled uniformly by normalizing isotropic Gaussian coefficient vectors. Every direction is therefore unit length in parameter space. For each candidate, actual finite functional RMS drift was measured separately on calibration and held-out test inputs at signed displacements t = ±0.025, ±0.05, ±0.1. The selection score is the mean squared RMS drift across all six signed displacement evaluations. No test score is used in candidate selection.

For candidate-pool sizes K = 1, 2, 4, 8, 16, 32, 64, 128, twenty independently drawn subsets were sampled without replacement per model and K. The candidate with the smallest calibration score was selected; its test score was then evaluated. Repeated subset draws are averaged within model before across-model inference. Models, not directions or subset draws, are the inferential units. The full 128-candidate test lower tail is reported only as a descriptive observed candidate-pool diagnostic, not as an attainable population optimum.

## Main results

'''
 report+='### Calibration selection curve (held-out test score)\n\n'+S.to_markdown(index=False,floatfmt='.5g')+'\n\n'
 report+='### K=128 versus K=1 paired model-level differences\n\n'+pd.read_csv(OUT/'K128_vs_K1_paired.csv').to_markdown(index=False,floatfmt='.5g')+'\n\n'
 report+='### Calibration/test rank reliability\n\n'+pd.read_csv(OUT/'calibration_test_rank_reliability.csv').to_markdown(index=False,floatfmt='.4g')+'\n\n'
 report+='### Orientation spread summaries\n\n'+pd.read_csv(OUT/'orientation_spread_summary.csv').to_markdown(index=False,floatfmt='.5g')+'\n\n'
 report+='## Interpretation limits\n\n- This is an empirical finite-sample study at three displacement magnitudes, not a continuous-path certificate or population guarantee.\n- The 128-candidate minimum is only the best observed test candidate in a finite random pool and is not a selectable benchmark; selection uses calibration only.\n- Candidate directions share a model-specific subspace and are nested observations. Across-model inference uses 20 trained models per dataset/activation condition (10 per split), not 2,560 independent directions.\n- The two data splits are independent cohorts, not repeated measures of the same trained models.\n- Calibration and test input sets are separate, but finite sample noise can affect ranking, particularly for the smaller Breast Cancer test partition.\n- The selected eight-dimensional subspace lies inside the numerical right nullspace for all 120 fitted models (nullity is parameter count minus numerical Jacobian rank); it is therefore an exact numerical-null slice under the stated threshold, not a generic smallest-nonzero-singular subspace.\n- This experiment tests orientation selection within one fixed 8D nullspace slice, one probe size, and one training recipe. It does not establish universal transfer across architectures or datasets.\n- ReLU finite drift can be exactly zero on sampled test points for some directions; additive scores are primary and zero values are retained rather than floored.\n- No originality claim is made.\n'
 (OUT/'REPORT.md').write_text(report)
 # Hash and archive
 import shutil; shutil.copy2(__file__,OUT/'run_experiment4f_orientation.py')
 files=sorted(f for f in OUT.iterdir() if f.is_file() and f.name!='SHA256SUMS.txt')
 (OUT/'SHA256SUMS.txt').write_text(''.join(hashlib.sha256(f.read_bytes()).hexdigest()+'  '+f.name+'\n' for f in files))
 z=Path('/mnt/data/experiment4f_orientation.zip')
 with zipfile.ZipFile(z,'w',zipfile.ZIP_DEFLATED) as zh:
  for f in sorted(OUT.iterdir()):
   if f.is_file(): zh.write(f,arcname='experiment4f_orientation/'+f.name)
 with zipfile.ZipFile(z) as zh: assert zh.testzip() is None
 # verify checksum list and archive
 for line in (OUT/'SHA256SUMS.txt').read_text().splitlines():
  h,n=line.split('  ',1); assert hashlib.sha256((OUT/n).read_bytes()).hexdigest()==h
 print('VERIFIED',z.stat().st_size,'bytes',len(files)+1,'files',flush=True)
if __name__=='__main__': main()
