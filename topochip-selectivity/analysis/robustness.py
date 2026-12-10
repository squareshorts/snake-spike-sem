from pathlib import Path
import numpy as np,pandas as pd,statsmodels.formula.api as smf
from scipy.spatial.distance import cdist
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import r2_score,mean_squared_error
ROOT=Path(__file__).resolve().parent; O=ROOT/'results';d=pd.read_csv(O/'designs.csv');s=d[d.valid&d.fig2].reset_index(drop=True).copy();s['countgroup']=np.minimum(s['count'],4);s['loggap']=np.log2(s.gap);s['g']=s.loggap
# Fully interacted size-specific regressions; test heterogeneity via linear Wald contrast, avoid rank deficient spline-count design.
co=[]
for dat,ss in [('filtered',s),('all',d[d.valid].copy())]:
 ss=ss.copy();ss['g']=np.log2(ss.gap);ss['countgroup']=np.minimum(ss['count'],3)
 for spec,c in [('main','bs(coverage,df=5)+C(countgroup)+bs(rough,df=4)+bs(lograd,df=4)+bs(compact,df=4)+bs(ecc,df=4)+bs(extent,df=4)'),('simple','bs(coverage,df=4)+logcount+rough+lograd+compact+ecc+extent')]:
  for size,t in ss.groupby('size'):
   f=smf.ols('contrast~g+'+c,t).fit(cov_type='HC3');lo,hi=f.conf_int().loc['g'];co.append([dat,spec,size,len(t),f.params.g,lo,hi,f.bse.g,np.linalg.matrix_rank(f.model.exog),f.model.exog.shape[1]])
cc=pd.DataFrame(co,columns=['dataset','spec','size','n','beta','lo','hi','se','rank','p']);cc.to_csv(O/'size_robust.csv',index=False);print(cc.to_string(index=False));
# Match sensitivity, include a broader set and stricter tolerances. Use nonoverlapping pairs, no outcomes in assignment.
sh=['rough','lograd','compact','ecc','extent'];Z=StandardScaler().fit_transform(s[sh]);rng=np.random.default_rng(715);res=[]
for ctol,dtol,ratio in [(.01,.75,1.10),(.02,1,1.15),(.03,1.25,1.15),(.02,1,1.25)]:
 rows=[]
 for (size,nf),t in s.groupby(['size','count']):
  ix=t.index.to_numpy();z=Z[ix];D=cdist(z,z);c=t.coverage.to_numpy();g=t.loggap.to_numpy();dc=np.abs(c[:,None]-c[None,:]);dg=np.abs(g[:,None]-g[None,:]);i,j=np.where(np.triu((dc<=ctol)&(D<=dtol)&(dg>=np.log2(ratio)),1));order=np.argsort(D[i,j]+dc[i,j]/ctol,kind='stable');used=set()
  for a in order:
   l,h=ix[i[a]],ix[j[a]]
   if l in used or h in used:continue
   used|={l,h};l,h=sorted([l,h],key=lambda k:s.loc[k,'loggap']);rows.append([size,s.loc[h,'contrast']-s.loc[l,'contrast'],s.loc[h,'loggap']-s.loc[l,'loggap']])
 m=pd.DataFrame(rows,columns=['size','delta','dg'])
 for sz,t in [('all',m),*m.groupby('size')]:
  v=t.delta.to_numpy(); bs=v[rng.integers(len(v),size=(5000,len(v)))].mean(axis=1);res.append((ctol,dtol,ratio,sz,len(v),v.mean(),*np.quantile(bs,[.025,.975]),t.dg.mean()))
rr=pd.DataFrame(res,columns=['coverage_tol','shape_tol','gap_ratio','size','n','mean','lo','hi','mean_log2_gap_diff']);rr.to_csv(O/'match_robust.csv',index=False);print(rr.to_string(index=False))
# Nonparametric prediction using efficient fixed hyperparameters. Held size is a stringent extrapolation test; use relative and absolute gap separately.
features=['coverage','size','logcount','rough','lograd','compact','ecc','extent']; pred=[]
for mode,folds in [('random',list(KFold(5,shuffle=True,random_state=42).split(s))),('held_size',[(np.flatnonzero(s['size']!=g),np.flatnonzero(s['size']==g)) for g in sorted(s['size'].unique())]),('held_count',[(np.flatnonzero(s.countgroup!=g),np.flatnonzero(s.countgroup==g)) for g in sorted(s.countgroup.unique())])]:
 for name,fs in [('base',features),('base+gap',features+['loggap']),('base+relative_gap',features+['relgap'])]:
  yp=np.zeros(len(s));
  for j,(tr,te) in enumerate(folds):
   model=HistGradientBoostingRegressor(max_iter=70,max_leaf_nodes=12,min_samples_leaf=40,l2_regularization=2,random_state=42);model.fit(s.loc[tr,fs],s.loc[tr,'contrast']);yp[te]=model.predict(s.loc[te,fs]);pred.append([mode,name,str(j),len(te),r2_score(s.loc[te,'contrast'],yp[te]),mean_squared_error(s.loc[te,'contrast'],yp[te])]);
  pred.append([mode,name,'pooled',len(s),r2_score(s.contrast,yp),mean_squared_error(s.contrast,yp)])
pd.DataFrame(pred,columns=['split','model','fold','n','r2','mse']).to_csv(O/'prediction_hgb.csv',index=False);print(pd.DataFrame(pred,columns=['split','model','fold','n','r2','mse']).query("fold=='pooled'").to_string(index=False))
