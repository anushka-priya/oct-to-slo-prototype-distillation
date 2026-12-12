import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.optimize import minimize_scalar
from sklearn.metrics import roc_auc_score, average_precision_score, log_loss

if not __debug__:
    raise RuntimeError("Run without -O to enable validation checks.")
if len(sys.argv) != 2:
    raise SystemExit("Usage: python analysis/recompute.py /path/to/unzipped-scores")
src = Path(sys.argv[1]).resolve()
if src.is_relative_to(Path(__file__).resolve().parents[1]):
    raise ValueError("Keep private scores outside the repository.")
out = src / "analysis"
out.mkdir(exist_ok=True)
settings = json.loads((src / "validation_settings.json").read_text())
seeds = sorted({int(k.split("_seed")[1]) for k in settings if not k.startswith("E5")})
assert seeds in [list(range(42,45)), list(range(42,47))]
assert set(settings) == {f"E{i}_seed{j}" for i in range(5) for j in seeds} | {"E5_seed42"}

def save(name, rows):
    frame = pd.DataFrame(rows)
    frame.to_csv(out/(name+'.csv'),index=False)
    return frame

def ece(y,p):
    bins = np.minimum((15*p).astype(int),14)
    return np.abs(np.bincount(bins,weights=p-y)).sum()/len(y)

def measures(y,p,pred):
    tp,fp = int(pred[y==1].sum()),int(pred[y==0].sum())
    fn,tn = int(y.sum())-tp,len(y)-int(y.sum())-fp
    return dict(auc=roc_auc_score(y,p),ap=average_precision_score(y,p),
                sens=tp/(tp+fn),spec=tn/(tn+fp),tp=tp,fp=fp,tn=tn,fn=fn,ppv=tp/(tp+fp) if tp+fp else np.nan)

def ranked_risk(y,p):
    order = np.argsort(-abs(p-.5),kind='stable')
    incorrect = (p[order]>=.5)!=y[order]
    return incorrect.cumsum()/np.arange(1,len(p)+1)

def gap(frame):
    return (frame.logit1-frame.logit0).to_numpy()

def fit_temperature(z,y):
    def nll(log_t):
        x = z/np.exp(log_t)
        return (np.logaddexp(0,x)-y*x).mean()
    return np.exp(minimize_scalar(nll,method='bounded',bounds=(-8,8)).x)

test = pd.read_csv(src/'test_predictions.csv',float_precision='round_trip').sort_values(['checkpoint','filename'])
summary = pd.read_csv(src/'test_summary.csv').set_index('checkpoint')
assert summary.index.is_unique
assert len(test)==3000*len(settings) and test.filename.nunique()==3000 and test.notna().all().all()
assert set(test.checkpoint)==set(summary.index)==set(settings)
assert not test.duplicated(['filename','checkpoint']).any()
assert test.groupby('filename')[['race','gender','y']].nunique().eq(1).all().all()
assert test.pred_at_val90spec.dtype==bool
validation, results, groups, curves, scores, bins = [],[],[],[],{},[]
ref = None
for key, g in test.groupby('checkpoint'):
    m,seed = key.split('_seed')
    config = settings[key]
    tag = dict(model=m,seed=int(seed))
    val = pd.read_csv(src / (key + ".csv"), float_precision="round_trip").sort_values("filename")
    assert len(val)==val.filename.nunique()==1000 and val.y.sum()==83
    assert set(val.filename).isdisjoint(set(g.filename))
    ids = list(zip(val.filename,val.y))
    if ref is None:
        ref = ids
    assert ref==ids
    vy,vz = val.y.to_numpy(),gap(val)
    assert np.allclose(expit(vz),val.p_positive,atol=1e-6)
    slope_at_zero=np.mean((.5-vy)*vz)
    T=fit_temperature(vz,vy)
    assert np.isclose(1/T,1/config["temperature"],atol=1e-6,rtol=1e-4)
    cutoff = np.sort(vz[vy==0])[825]
    assert abs(cutoff-config['threshold']) < 1e-12
    vpred = vz>config['threshold']
    validation.append(dict(**tag,**config,**measures(vy,val.p_positive.to_numpy(),vpred),
                           refit_T=T,nll_slope_at_zero_inverse_T=slope_at_zero,negative_rank826=cutoff))
    y,z = g.y.to_numpy(),gap(g)
    assert len(y)==3000 and sum(y)==261
    p,c = g.p_positive.to_numpy(),g.p_calibrated.to_numpy()
    assert np.allclose(p,expit(z)) and np.allclose(c,expit(z/config['temperature']))
    pred = z>config['threshold']
    assert (pred==g.pred_at_val90spec).all()
    v = measures(y,z,pred)
    assert np.allclose([v['auc'],v['ap'],v['sens'],v['spec']],summary.loc[key],atol=1e-10,rtol=0)
    scores[key]=p
    r = ranked_risk(y,p)
    for j,risk in enumerate(r,1):
        curves.append(dict(**tag,retained=j,risk=risk))
    for scale,prob in [('raw',p),('scaled',c)]:
        for b in range(15):
            subset = np.minimum((15*prob).astype(int),14)==b
            if subset.any():
                bins.append(dict(**tag,scale=scale,bin_index=b,n=subset.sum(),
                                 prediction=prob[subset].mean(),frequency=y[subset].mean()))
    es={}
    for field in ['race','gender']:
        differences=[]
        for value in sorted(g[field].unique()):
            mask = (g[field]==value).to_numpy()
            a = roc_auc_score(y[mask],p[mask])
            groups.append(dict(**tag,field=field,group=value,n=mask.sum(),positives=y[mask].sum(),auc=a))
            differences.append(abs(v['auc']-a))
        es[field+'_es']=v['auc']/(1+sum(differences))
    results.append(dict(**tag,**v,**es,raw_ece=ece(y,p),scaled_ece=ece(y,c),
        mean_p=p.mean(),mean_scaled=c.mean(),raw_nll=log_loss(y,p),scaled_nll=log_loss(y,c),
        raw_brier=np.mean((p-y)**2),scaled_brier=np.mean((c-y)**2),aurc=r.mean(),
        risk25=r[749],risk50=r[1499],risk80=r[2399],risk100=r[-1]))
vdf=save('validation',validation)
tdf=save('test',results)
save('subgroups',groups)
save('calibration_bins',bins)
save('risk_coverage',curves)
save('means',tdf.drop(columns='seed').groupby('model').mean().reset_index())
save('validation_means',vdf.groupby('model')[['auc','ap','sens','spec']].mean().reset_index())

rng=np.random.default_rng(417)
weights=np.zeros((2001,len(y)),dtype=np.int16)
weights[0]=1
for label in (0,1):
    ix=np.flatnonzero(y==label)
    weights[1:,ix]=rng.multinomial(len(ix),np.full(len(ix),1/len(ix)),2000)

def boot_auc(p,idx):
    order=idx[np.argsort(p[idx])]
    starts=np.r_[0,np.flatnonzero(np.diff(p[order]))+1]
    values=[]
    for batch in np.array_split(weights,40):
        pos=np.add.reduceat(batch[:,order]*y[order],starts,axis=1)
        neg=np.add.reduceat(batch[:,order]*(1-y[order]),starts,axis=1)
        denom=pos.sum(1)*neg.sum(1)
        assert (denom>0).all()
        values.extend((pos*(neg.cumsum(1)-neg/2)).sum(1)/denom)
    assert np.isclose(values[0],roc_auc_score(y[idx],p[idx]))
    return np.array(values)

boot={}
group_labels = g.copy()
for key,p in scores.items():
    model=key[:2]
    if model=='E5':
        continue
    vals=[boot_auc(p,np.arange(len(y)))]
    if model in ('E0','E3'):
        for attr,a,b in [('race','white','black'),('gender','female','male')]:
            vals.append(boot_auc(p,np.flatnonzero(group_labels[attr]==a))-boot_auc(p,np.flatnonzero(group_labels[attr]==b)))
    boot.setdefault(model,[]).append(np.array(vals))
diffs=[]
for a,b in [('E3','E1'),('E3','E4'),('E3','E0'),('E1','E0'),('E2','E0'),('E4','E0'),('E3','E2')]:
    labels=['AUROC','White minus Black','Female minus male'] if (a,b)==('E3','E0') else ['AUROC']
    for j,label in enumerate(labels):
        paired=np.array(boot[a])[:,j]-np.array(boot[b])[:,j]
        values=paired.mean(axis=0)
        low,high=np.quantile(values[1:],[.025,.975])
        diffs.append(dict(metric=label,contrast=a+' - '+b,**{f"seed{seed}":paired[i,0] for i,seed in enumerate(seeds)},delta=values[0],low=low,high=high))
save('paired',diffs)
hist = pd.read_csv(src / "history.csv")
for row in vdf.itertuples():
    h = hist[(hist.model == row.model) & (hist.seed == row.seed)].sort_values("epoch")
    if len(seeds) == 3 and row.model == "E5" and h.empty:
        print("Historical OCT epoch history unavailable. Skipping that epoch check.")
        continue
    assert h.epoch.tolist() == list(range(1, 11))
    assert int(h.loc[h.auroc.idxmax(), "epoch"]) == row.epoch
    assert abs(h.auroc.max() - row.auc) < (0.000051 if len(seeds) == 3 else 1e-8)
print(tdf.groupby("model").auc.agg(["mean", "std"]))
print("Verified", len(settings), "checkpoints and", len(test), "test predictions.")
