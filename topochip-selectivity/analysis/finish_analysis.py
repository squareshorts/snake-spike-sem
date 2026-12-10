from pathlib import Path
import os, sys, hashlib
os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import numpy as np,pandas as pd,statsmodels.formula.api as smf
from scipy.stats import spearmanr
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import r2_score,mean_squared_error
from sklearn.preprocessing import StandardScaler
from scipy.spatial.distance import cdist
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent; OUT=ROOT/'results';OUT.mkdir(exist_ok=True)
p=Path(sys.argv[1]) if len(sys.argv)>1 else ROOT.parent/'41467_2025_60567_MOESM8_ESM.xlsx'
d=pd.read_csv(OUT/'designs.csv');c=pd.read_csv(OUT/'coefficients.csv',dtype={'size':str});s=d[d.valid&d.fig2].reset_index(drop=True).copy();predictors=['coverage','size','logcount','rough','lograd','compact','ecc','extent'];ylist=['logpa','logsa','contrast'];k=KFold(5,shuffle=True,random_state=42);preds=[]
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures
from sklearn.multioutput import MultiOutputRegressor
# exact group for size and coarsened count. Evaluate separate generalization scenarios.
s['countgroup']=np.minimum(s['count'],4)
for mode,folds in [('random',list(k.split(s))),('held_size',[(np.flatnonzero(s['size']!=g),np.flatnonzero(s['size']==g)) for g in sorted(s['size'].unique())]),('held_count',[(np.flatnonzero(s.countgroup!=g),np.flatnonzero(s.countgroup==g)) for g in sorted(s.countgroup.unique())])]:
 for model,features in [('coverage',['coverage']),('coverage+gap',['coverage','loggap']),('base',predictors),('base+gap',predictors+['loggap'])]:
  for y in ylist:
   yp=np.zeros(len(s));
   for j,(tr,te) in enumerate(folds):
    mod=make_pipeline(StandardScaler(),PolynomialFeatures(2,include_bias=False),StandardScaler(),Ridge(alpha=10)).fit(s.loc[tr,features],s.loc[tr,y]);yp[te]=mod.predict(s.loc[te,features]);preds.append((mode,model,y,str(j),len(te),r2_score(s.loc[te,y],yp[te]),mean_squared_error(s.loc[te,y],yp[te])))
   preds.append((mode,model,y,'pooled',len(s),r2_score(s[y],yp),mean_squared_error(s[y],yp)))
pr=pd.DataFrame(preds,columns=['split','model','outcome','fold','n','r2','mse']);pr.to_csv(OUT/'prediction.csv',index=False);print(pr.query("fold=='pooled' and outcome=='contrast'").to_string(index=False))
# Greedy nonoverlapping geometric matching without outcome information. Exact size and count, coverage <= .02, standardized shape distance <= 1.0, gap ratio >= 1.15. Sort by control distance only, use deterministic index order.
rows=[]
for (sz,nf),t in s.groupby(['size','count']):
 if len(t)<2:continue
 inds=t.index.to_numpy(); z=StandardScaler().fit(s[['rough','lograd','compact','ecc','extent']]).transform(t[['rough','lograd','compact','ecc','extent']]);dist=cdist(z,z); delta=np.abs(t.coverage.to_numpy()[:,None]-t.coverage.to_numpy()[None,:]); gd=np.abs(t.loggap.to_numpy()[:,None]-t.loggap.to_numpy()[None,:]);ii,jj=np.where(np.triu((delta<=.02)&(dist<=1)&(gd>=np.log2(1.15)),1)); order=np.argsort(dist[ii,jj]+delta[ii,jj]/.02,kind='stable');used=set()
 for q in order:
  a,b=inds[ii[q]],inds[jj[q]]
  if a in used or b in used:continue
  used.update([a,b]);a,b=sorted([a,b],key=lambda i:s.loc[i,'loggap']);diff=s.loc[b,ylist]-s.loc[a,ylist];rows.append([sz,nf,int(s.loc[a,'id']),int(s.loc[b,'id']),s.loc[b,'loggap']-s.loc[a,'loggap'],s.loc[b,'coverage']-s.loc[a,'coverage'],dist[ii[q],jj[q]],*[diff[y] for y in ylist]])
m=pd.DataFrame(rows,columns=['size','count','id_low','id_high','dg','dc','distance',*ylist]);m.to_csv(OUT/'pairs.csv',index=False);print('matched',len(m),m.groupby('size').size(),m[['dg','dc',*ylist]].mean())
# matched contrasts with percentile pairs bootstrap, fixed matching.
rng=np.random.default_rng(711); summary=[]
for name,t in [('all',m),*[(str(k),v) for k,v in m.groupby('size')]]:
 for y in ylist:
  ar=t[y].to_numpy(); b=ar[rng.integers(0,len(ar),(5000,len(ar)))].mean(axis=1);summary.append((name,y,len(ar),ar.mean(),*np.quantile(b,[.025,.975])))
ms=pd.DataFrame(summary,columns=['size','outcome','n','mean','lo','hi']);ms.to_csv(OUT/'pair_summary.csv',index=False);print(ms.to_string(index=False))
# Figures: 3 models, species ratio, three size groups; direct observed partial residuals from full nuisance model.
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'figure.dpi':160})
fig,ax=plt.subplots(1,2,figsize=(10,4.3),layout='constrained'); colors={'logpa':'#0072B2','logsa':'#D55E00','contrast':'#333333'}
for j,model in enumerate(['coverage','count','shape']):
 for k,y in enumerate(ylist):
  q=c.query("dataset=='filtered' and gap=='gap' and size=='all' and model==@model and outcome==@y").iloc[0];ax[0].errorbar(q.beta,j+(k-1)*.18,xerr=[[q.beta-q.lo],[q.hi-q.beta]],fmt='o',color=colors[y],label={'logpa':'P. aeruginosa','logsa':'S. aureus','contrast':'Log ratio'}[y] if j==0 else None,capsize=2)
ax[0].set_yticks(range(3),['Coverage + size','+ feature count','+ shape / roughness']);ax[0].invert_yaxis();ax[0].axvline(0,color='.6',lw=1);ax[0].set_xlabel('Change in log fluorescence per doubling of gap');ax[0].legend(frameon=False,loc='upper center',bbox_to_anchor=(.5,-.20),ncol=3,fontsize=8);ax[0].set_title('A   Sequential adjustment',loc='left',fontweight='bold')
for j,sz in enumerate(['10','20','28']):
 for k,g in enumerate(['gap','avg','q90']):
  q=c.query("dataset=='filtered' and gap==@g and size==@sz and model=='shape' and outcome=='contrast'").iloc[0];ax[1].errorbar(q.beta,j+(k-1)*.18,xerr=[[q.beta-q.lo],[q.hi-q.beta]],fmt=['o','s','^'][k],color=['#333333','#009E73','#CC79A7'][k],label=['Maximum','Mean','90th percentile'][k] if j==0 else None,capsize=2)
ax[1].set_yticks(range(3),['10 µm','20 µm','28 µm']);ax[1].invert_yaxis();ax[1].axvline(0,color='.6',lw=1);ax[1].set_xlabel('Change in log species ratio per doubling of gap');ax[1].set_title('B   Within-size sensitivity',loc='left',fontweight='bold');ax[1].legend(frameon=False,loc='upper center',bbox_to_anchor=(.5,-.20),ncol=3,fontsize=8);fig.savefig(OUT/'figure1.pdf');fig.savefig(OUT/'figure1.png');plt.close(fig)
