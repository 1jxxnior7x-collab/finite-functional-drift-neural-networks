import zipfile, io, numpy as np, pandas as pd
from pathlib import Path

P=Path(__file__).resolve().parents[1]
Z=P/'evidence/stage5_reproducibility_package.zip'

with zipfile.ZipFile(Z) as z:
    def read(arc,fn):
        with zipfile.ZipFile(z.open('stage5_reproducibility_package/original_archives/'+arc)) as a:
            return pd.read_csv(a.open(fn))

    f=read('experiment4f_orientation.zip','experiment4f_orientation/calibration_selection_curve.csv')
    g=read('experiment4g_final.zip','experiment4g_final/calibration_sample_candidate_results.csv')

# Aggregate repeats within model and condition
fm=f.groupby(['split','dataset','activation','model','seed','K'],as_index=False).agg(test_score=('test_score','mean'))
gm=g.groupby(['split','dataset','activation','model','seed','calibration_size','K'],as_index=False).agg(test_score=('selected_test_score','mean'))

contrasts=[]

for ds in ['breast_cancer','digits']:
    for act in ['gelu','relu','tanh']:
        x=fm[(fm.dataset==ds)&(fm.activation==act)].pivot(
            index=['split','model','seed'],columns='K',values='test_score')
        contrasts.append(('4F',ds,act,'K128-K1',x[128]-x[1]))

for ds in ['breast_cancer','digits']:
    for act in ['gelu','relu','tanh']:
        x=gm[(gm.dataset==ds)&(gm.activation==act)].pivot(
            index=['split','model','seed'],
            columns=['calibration_size','K'],values='test_score')
        contrasts.append(('4G',ds,act,'full-n8 at K128',
                          x[('full',128)]-x[('8',128)]))

B=20000
out=[]

for i,(study,ds,act,label,d) in enumerate(contrasts):
    d=d.dropna()
    splits=sorted(d.index.get_level_values('split').unique())
    arrays=[d.xs(s,level='split').to_numpy(float) for s in splits]
    est=np.mean([a.mean() for a in arrays])

    rng=np.random.default_rng(2026121700+i)
    bs=np.zeros(B)

    for a in arrays:
        idx=rng.integers(0,len(a),(B,len(a)))
        bs += a[idx].mean(axis=1)/len(arrays)

    lo,hi=np.quantile(bs,[.025,.975])

    # Two-sided bootstrap sign-tail, add-one correction
    p=min(1.0,2*min(
        (np.count_nonzero(bs<=0)+1)/(B+1),
        (np.count_nonzero(bs>=0)+1)/(B+1)
    ))

    out.append(dict(
        study=study,
        dataset=ds,
        activation=act,
        contrast=label,
        n_models=len(d),
        mean_difference=est,
        ci_low_95=lo,
        ci_high_95=hi,
        p_raw_bootstrap=p,
        models_improved=int((d<0).sum())
    ))

# Holm adjusted p values
raw=np.array([r['p_raw_bootstrap'] for r in out])
order=np.argsort(raw)
adj=np.empty(len(raw))
running=0

for rank,ix in enumerate(order):
    val=min(1,(len(raw)-rank)*raw[ix])
    running=max(running,val)
    adj[ix]=running

for r,p in zip(out,adj):
    r['holm_adjusted_p']=p

res=pd.DataFrame(out)
outdir=Path(__file__).resolve().parent
outdir.mkdir(exist_ok=True)

res.to_csv(outdir/'stage5_independent_bootstrap_reanalysis.csv',index=False)

print(res.to_string(index=False,float_format=lambda x:f'{x:.8g}'))
print('\nSaved',outdir)
