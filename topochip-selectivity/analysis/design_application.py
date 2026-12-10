"""Additional descriptive checks for the biomimetic surface-design analysis."""
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

root = Path(__file__).resolve().parent
out = root / 'results'
d = pd.read_csv(out / 'designs.csv').query('valid and fig2').set_index('id')
p = pd.read_csv(out / 'pairs.csv')
assert len(d) == 2091 and len(p) == 387
low = d.loc[p.id_low].reset_index(drop=True)
high = d.loc[p.id_high].reset_index(drop=True)
assert np.allclose(high.loggap-low.loggap, p.dg)
assert np.allclose(high.contrast-low.contrast, p.contrast)
controls = ['coverage', 'rough', 'lograd', 'compact', 'ecc', 'extent']
# Differences are in units of the retained library's population SD.
x = (high[controls] - low[controls]) / d[controls].std(ddof=0)
pd.DataFrame({'descriptor':controls, 'signed_standardized_difference':x.mean().values,
              'mean_absolute_standardized_difference':x.abs().mean().values}).to_csv(out/'matched_balance.csv',index=False)
p['joint_mean'] = (p.logpa + p.logsa)/2
p['joint_max'] = high[['logpa','logsa']].max(axis=1)-low[['logpa','logsa']].max(axis=1)
p['both_lower'] = ((p.logpa<0)&(p.logsa<0)).astype(float)
p['both_higher'] = ((p.logpa>0)&(p.logsa>0)).astype(float)
p['only_pa_lower'] = ((p.logpa<0)&(p.logsa>0)).astype(float)
p['only_sa_lower'] = ((p.logpa>0)&(p.logsa<0)).astype(float)
assert np.all(p[['both_lower','both_higher','only_pa_lower','only_sa_lower']].sum(axis=1)==1)
rng=np.random.default_rng(816); joint=[]; adjusted=[]; single=[]
for name,t in [('all',p),*p.groupby('size')]:
    for col in ['joint_mean','joint_max','both_lower','both_higher','only_pa_lower','only_sa_lower']:
        v=t[col].to_numpy(); boot=v[rng.integers(0,len(v),(5000,len(v)))].mean(axis=1)
        joint.append((name,col,len(v),v.mean(),*np.quantile(boot,[.025,.975])))
    fit=sm.OLS(t.contrast,sm.add_constant(x.loc[t.index])).fit(cov_type='HC3')
    adjusted.append((name,len(t),fit.params['const'],*fit.conf_int().loc['const']))
for size,t in d.query('count==1').groupby('size'):
    f=smf.ols('contrast~loggap+bs(coverage,df=5)+bs(rough,df=4)+bs(lograd,df=4)+bs(compact,df=4)+bs(ecc,df=4)+bs(extent,df=4)',t).fit(cov_type='HC3')
    assert np.linalg.matrix_rank(f.model.exog)==f.model.exog.shape[1]
    single.append((size,len(t),f.params.loggap,*f.conf_int().loc['loggap']))
j=pd.DataFrame(joint,columns=['size','outcome','n','mean','lo','hi']); j.to_csv(out/'joint_attachment.csv',index=False)
a=pd.DataFrame(adjusted,columns=['size','n','mean','lo','hi']); a.to_csv(out/'matched_adjusted.csv',index=False)
s=pd.DataFrame(single,columns=['size','n','beta','lo','hi']); s.to_csv(out/'single_feature.csv',index=False)
print(j.to_string(index=False));print(a.to_string(index=False));print(s.to_string(index=False))
# Generate manuscript table, keeping numerical values tied to the saved outputs.
ci=lambda b,lo,hi:f'{b:.3f} [{lo:.3f}, {hi:.3f}]'
lines=[]
for row in s.itertuples(index=False):
    t=a[a['size']==row.size].iloc[0]
    lines.append(f'{row.size} & {row.n} & {ci(row.beta,row.lo,row.hi)} & {t.n} & {ci(t["mean"],t.lo,t.hi)} '+r'\\')
(root.parent/'additional_table.tex').write_text('\n'.join(lines)+'\n'+r'\bottomrule'+'\n')
