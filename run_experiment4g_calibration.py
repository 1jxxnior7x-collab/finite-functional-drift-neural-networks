import time,hashlib,zipfile,shutil
from pathlib import Path
import numpy as np,pandas as pd,torch
from torch import nn
from torch.func import functional_call,jacrev,vmap
from sklearn.datasets import load_digits,load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

OUT=Path(__file__).resolve().parent / 'results_4g'
OUT.mkdir(exist_ok=True)

torch.set_num_threads(1)
DT=torch.float64
DATA=['digits','breast_cancer']
ACT=['tanh','gelu','relu']
SPLITS=[0,1]
TVALS=[.025,.05,.1]
PATHS=[(t,s) for t in TVALS for s in (-1,1)]
N_CAND=128
N_REP=20
NSIZES=['8','16','32','full']
KS=[1,8,32,128]


class Net(nn.Module):
 def __init__(self,di,do,a):
  super().__init__()
  self.l1=nn.Linear(di,8)
  self.l2=nn.Linear(8,8)
  self.l3=nn.Linear(8,do)
  self.a=a

 def act(self,x):
  return torch.tanh(x) if self.a=='tanh' else (
   torch.nn.functional.gelu(x) if self.a=='gelu' else torch.relu(x)
  )

 def forward(self,x):
  return self.l3(self.act(self.l2(self.act(self.l1(x)))))


def split_data(name,split):
 d=load_digits() if name=='digits' else load_breast_cancer()
 X=d.data.astype(float)
 y=d.target.astype(int)
 seeds=[(4501,4502,4503),(5501,5502,5503)][split]

 Xtr,Xtmp,ytr,ytmp=train_test_split(
  X,y,test_size=.4,random_state=seeds[0],stratify=y
 )
 Xp,Xtmp2,yp,ytmp2=train_test_split(
  Xtmp,ytmp,test_size=.5,random_state=seeds[1],stratify=ytmp
 )
 Xc,Xt,yc,yt=train_test_split(
  Xtmp2,ytmp2,test_size=.5,random_state=seeds[2],stratify=ytmp2
 )

 sc=StandardScaler().fit(Xtr)
 return (
  (sc.transform(Xtr),ytr),
  (sc.transform(Xp),yp),
  (sc.transform(Xc),yc),
  (sc.transform(Xt),yt),
  (10 if name=='digits' else 2)
 )


def flat(m):
 ns=[]
 sh=[]
 sz=[]
 vals=[]
 for n,p in m.named_parameters():
  ns.append(n)
  sh.append(tuple(p.shape))
  sz.append(p.numel())
  vals.append(p.detach().reshape(-1))
 return ns,sh,sz,torch.cat(vals).to(DT)


def unflat(v,ns,sh,sz):
 d={}
 k=0
 for n,s,z in zip(ns,sh,sz):
  d[n]=v[k:k+z].reshape(s)
  k+=z
 return d


def ci_mean(x,seed):
 x=np.asarray(x,float)
 rng=np.random.default_rng(seed)
 b=x[rng.integers(0,len(x),(20000,len(x)))].mean(1)
 return (
  float(x.mean()),
  float(np.quantile(b,.025)),
  float(np.quantile(b,.975))
 )


def main():
 t0=time.time()
 rows=[]
 modelrows=[]
 nmodel=0

 rp=OUT/'calibration_sample_candidate_results.csv'
 dp=OUT/'model_diagnostics.csv'

 if rp.exists():
  rows=pd.read_csv(rp).to_dict('records')
 if dp.exists():
  modelrows=pd.read_csv(dp).to_dict('records')

 completed={
  (int(r['split']),r['dataset'],r['activation'],int(r['model']))
  for r in rows
 }

 for split in SPLITS:
  for ds in DATA:
   tr,pp,cc,tt,do=split_data(ds,split)

   Xtr=torch.tensor(tr[0],dtype=DT)
   ytr=torch.tensor(tr[1],dtype=torch.long)
   Xpool=pp[0]
   Xcal=torch.tensor(cc[0],dtype=DT)
   Xtest=torch.tensor(tt[0],dtype=DT)

   for a in ACT:
    for mi in range(10):
     seed=(
      (51000 if ds=='digits' else 61000)
      +(0 if a=='tanh' else 1000 if a=='gelu' else 2000)
      +mi+split*100000
     )

     if (split,ds,a,mi) in completed:
      nmodel+=1
      continue

     torch.manual_seed(seed)
     np.random.seed(seed)

     m=Net(Xtr.shape[1],do,a).to(dtype=DT)
     opt=torch.optim.Adam(m.parameters(),lr=.01)

     for ep in range(55):
      opt.zero_grad()
      loss=nn.functional.cross_entropy(m(Xtr),ytr)
      loss.backward()
      opt.step()

     names,shapes,sizes,p0=flat(m)

     def f(p,x):
      return functional_call(
       m,unflat(p,names,shapes,sizes),(x,)
      )

     fcal=f(p0,Xcal).detach()
     ftest=f(p0,Xtest).detach()

     rg=np.random.default_rng(seed+777)
     ix=rg.choice(
      len(Xpool),size=min(60,len(Xpool)),replace=False
     )
     Xp=torch.tensor(Xpool[ix],dtype=DT)

     J=jacrev(lambda p:f(p,Xp))(p0)
     J=J.reshape(-1,p0.numel()).detach().numpy()

     _,sv,Vh=np.linalg.svd(J,full_matrices=True)
     B=Vh[-8:,:]

     rng=np.random.default_rng(seed+404040)
     C=rng.normal(size=(N_CAND,8))
     C/=np.linalg.norm(C,axis=1,keepdims=True)
     V=C@B

     vmat=torch.tensor(V,dtype=DT)

     path_cal=np.zeros(
      (N_CAND*len(PATHS),len(Xcal)),dtype=np.float64
     )
     path_test=np.zeros(
      (N_CAND*len(PATHS),len(Xtest)),dtype=np.float64
     )

     path_specs=PATHS
     pbatch=torch.stack(
      [p0+s*t*vmat for t,s in path_specs],dim=1
     ).reshape(-1,p0.numel())

     vmapped=lambda pb,x: vmap(
      lambda pp:functional_call(
       m,unflat(pp,names,shapes,sizes),(x,)
      )
     )(pb)

     with torch.no_grad():
      for start in range(0,len(pbatch),24):
       end=min(start+24,len(pbatch))
       ppb=pbatch[start:end]

       oc=vmapped(ppb,Xcal)
       ot=vmapped(ppb,Xtest)

       dc=((oc-fcal.unsqueeze(0))**2).mean(-1).cpu().numpy()
       dt=((ot-ftest.unsqueeze(0))**2).mean(-1).cpu().numpy()

       path_cal[start:end]=dc
       path_test[start:end]=dt

     cal_sq=path_cal.reshape(
      N_CAND,len(PATHS),len(Xcal)
     ).mean(1)

     test_sq=path_test.reshape(
      N_CAND,len(PATHS),len(Xtest)
     ).mean(1)

     full_cal=cal_sq.mean(1)
     test_score=test_sq.mean(1)

     for ns in NSIZES:
      n=len(Xcal) if ns=='full' else min(int(ns),len(Xcal))

      for K in KS:
       for rep in range(N_REP):
        rrcal=np.random.default_rng(
         seed+800000+int(n)*1000+rep
        )
        rrcand=np.random.default_rng(
         seed+900000+K*100+rep
        )

        ixcal=rrcal.choice(
         len(Xcal),size=n,replace=False
        )
        cand=rrcand.choice(
         N_CAND,size=K,replace=False
        )

        score=cal_sq[np.ix_(cand,ixcal)].mean(1)
        chosen=int(cand[np.argmin(score)])

        selected_cal=float(score.min())
        selected_test=float(test_score[chosen])

        rows.append(dict(
         split=split,
         dataset=ds,
         activation=a,
         model=mi,
         seed=seed,
         calibration_n=n,
         calibration_size=ns,
         K=K,
         repeat=rep,
         selected_candidate=chosen,
         selected_calibration_score=selected_cal,
         selected_test_score=selected_test,
         full_calibration_score=float(full_cal[chosen]),
         test_score=float(test_score[chosen]),
         subset_to_full_cal_gap=float(
          full_cal[chosen]-selected_cal
         ),
         test_vs_full_cal=float(
          test_score[chosen]-full_cal[chosen]
         )
        ))

     modelrows=[
      r for r in modelrows
      if not (
       int(r['split'])==split
       and r['dataset']==ds
       and r['activation']==a
       and int(r['model'])==mi
      )
     ]

     modelrows.append(dict(
      split=split,
      dataset=ds,
      activation=a,
      model=mi,
      seed=seed,
      calibration_n=len(Xcal),
      test_n=len(Xtest),
      probe_n=len(ix),
      parameters=len(p0),
      numerical_nullity=int(
       len(p0)-(sv>sv[0]*1e-8).sum()
      ),
      calibration_score_sd=float(full_cal.std()),
      test_score_sd=float(test_score.std()),
      cal_test_spearman=float(
       pd.Series(full_cal).corr(
        pd.Series(test_score),method='spearman'
       )
      )
     ))

     nmodel+=1

     pd.DataFrame(rows).to_csv(rp,index=False)
     pd.DataFrame(modelrows).to_csv(dp,index=False)

     print(
      f'{nmodel}/120 {ds}/{a} split={split} '
      f'elapsed={time.time()-t0:.1f}s',
      flush=True
     )

 R=pd.DataFrame(rows)
 D=pd.DataFrame(modelrows)

 R.to_csv(OUT/'calibration_sample_candidate_results.csv',index=False)
 D.to_csv(OUT/'model_diagnostics.csv',index=False)

 M=R.groupby(
  [
   'split','dataset','activation','model','seed',
   'calibration_size','calibration_n','K'
  ],
  as_index=False
 ).agg(
  selected_test_score=('selected_test_score','mean'),
  selected_calibration_score=('selected_calibration_score','mean'),
  subset_to_full_cal_gap=('subset_to_full_cal_gap','mean'),
  test_vs_full_cal=('test_vs_full_cal','mean')
 )

 sums=[]

 for (ds,a,ns,K),g in M.groupby(
  ['dataset','activation','calibration_size','K']
 ):
  for metric in [
   'selected_test_score',
   'selected_calibration_score',
   'subset_to_full_cal_gap',
   'test_vs_full_cal'
  ]:
   mean,lo,hi=ci_mean(
    g[metric],20261300+len(sums)
   )
   sums.append(dict(
    dataset=ds,
    activation=a,
    calibration_size=ns,
    calibration_n=int(g.calibration_n.iloc[0]),
    K=K,
    metric=metric,
    models=len(g),
    mean=mean,
    ci_low=lo,
    ci_high=hi
   ))

 S=pd.DataFrame(sums)
 S.to_csv(OUT/'calibration_sample_summary.csv',index=False)

 piv=M.pivot_table(
  index=['split','dataset','activation','model','seed'],
  columns=['calibration_size','K'],
  values='selected_test_score'
 ).reset_index()

 contrasts=[]

 for (ds,a),g in piv.groupby(['dataset','activation']):
  for label,c1,c0 in [
   ('full_K128_vs_n8_K128',('full',128),('8',128)),
   ('full_K128_vs_full_K1',('full',128),('full',1))
  ]:
   d=g[c1].to_numpy()-g[c0].to_numpy()
   mean,lo,hi=ci_mean(
    d,20261400+len(contrasts)
   )

   contrasts.append(dict(
    dataset=ds,
    activation=a,
    contrast=label,
    models=len(d),
    mean_test_difference=mean,
    ci_low=lo,
    ci_high=hi,
    models_improved=int((d<0).sum()),
    models_equal=int((d==0).sum())
   ))

 C=pd.DataFrame(contrasts)
 C.to_csv(OUT/'paired_primary_contrasts.csv',index=False)

 def tab(metric,subset):
  q=S[
   (S.metric==metric)
   &(S.K==128)
   &(S.calibration_size.isin(subset))
  ].copy()

  return q.pivot(
   index=['dataset','activation'],
   columns='calibration_size',
   values='mean'
  ).reset_index().to_markdown(
   index=False,floatfmt='.5g'
  )

 report='''# Experiment 4G — Calibration sample-size sensitivity and subset-to-full-calibration score gap

## Purpose

Experiment 4G is the final controlled stage in this setup. It asks whether imperfect calibration-to-test transfer observed in 4F is driven by calibration sample size, candidate-pool size, or both. It does not claim to identify all possible distribution-shift mechanisms.

## Design

The 4F training recipe, two data splits, datasets, activations, and 120-model structure were reproduced. For each model, the same 60-probe, eight-dimensional numerical-nullspace slice and deterministic pool of 128 random unit orientations were reconstructed. For each candidate and each signed path magnitude, per-input squared output displacement was retained. Calibration selection was repeated using random subsets of 8, 16, 32, or all available calibration inputs, and candidate pools of K=1, 8, 32, or 128. Each combination used 20 independent resamples. The selected direction was evaluated on the untouched held-out test partition. Repeated resamples were averaged within model; models were the inferential units.

The primary selection score is the average over inputs and six signed paths of squared output displacement, equivalent to squared functional RMS drift up to the common output normalization. The subset-to-full-calibration score gap is the selected direction's full-calibration score minus its subset-calibration selection score. Positive values mean the subset score was lower than the full-calibration score. Because the full calibration set contains the subset, this is a descriptive gap, not an independent or unbiased estimate of selection optimism. Test outcomes never enter selection.

## Results

### Held-out score versus calibration sample size (K=128)

'''+tab('selected_test_score',['8','16','32','full'])+'''

### Held-out score versus candidate pool size (full calibration)

'''+tab('selected_test_score',['full'])+'''

### Primary paired contrasts (negative favors the first condition)

'''+C.to_markdown(index=False,floatfmt='.5g')+'''

### Subset-to-full-calibration score gap at K=128, by calibration sample size

'''+tab('subset_to_full_cal_gap',['8','16','32','full'])+'''

## Interpretation limits

- This is a controlled resampling study on two benchmark datasets and one architecture/training recipe; it is not a general distribution-shift study.
- The candidate orientations are nested within model-specific subspaces. The 128 candidates and 20 resamples are not independent model replicates. All primary inference is over 20 trained models per dataset/activation cell (10 per split).
- Calibration subsets are sampled without replacement from the existing calibration partition; the held-out test set remains untouched for selection.
- The candidate pool is fixed and deterministic per model across calibration sample sizes.
- The primary score uses mean squared output displacement across signed paths and inputs. It is empirical and does not establish a continuous-path stability certificate.
- No claim of universal calibration reliability or originality is made.
'''

(OUT/'REPORT.md').write_text(report)

shutil.copy2(__file__,OUT/'run_experiment4g_calibration.py')

files=sorted(
 f for f in OUT.iterdir()
 if f.is_file() and f.name!='SHA256SUMS.txt'
)

(OUT/'SHA256SUMS.txt').write_text(
 ''.join(
  hashlib.sha256(f.read_bytes()).hexdigest()+'  '+f.name+'\n'
  for f in files
 )
)

z=Path(__file__).resolve().parent/'experiment4g_final.zip'

with zipfile.ZipFile(z,'w',zipfile.ZIP_DEFLATED) as zh:
 for f in sorted(OUT.iterdir()):
  if f.is_file():
   zh.write(f,arcname='experiment4g_final/'+f.name)

with zipfile.ZipFile(z) as zh:
 assert zh.testzip() is None

for line in (OUT/'SHA256SUMS.txt').read_text().splitlines():
 h,n=line.split('  ',1)
 assert hashlib.sha256((OUT/n).read_bytes()).hexdigest()==h

print('VERIFIED',z.stat().st_size,'bytes',len(files)+1,'files')


if __name__=='__main__':
 main()
