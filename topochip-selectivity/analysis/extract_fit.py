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
x=pd.read_excel(p,sheet_name='Topo Descripts'); assert len(x)==2176 and x['Feature Id'].is_unique
bad=(x['Feature Coverage Percentage']/100-x['Feature Coverage']).abs()>1e-5;assert x.loc[bad,'Feature Id'].tolist()==[1,2]
# Match published Fig.2 filtered rows by unique fluorescence values and independent geometry keys.
flags={}
for sp,fig in [('PA','Fig.2 P.aer'),('SA','Fig.2 S.aur')]:
 f=pd.read_excel(p,sheet_name=fig); ix=x.set_index('Average '+sp,verify_integrity=True).loc[f.iloc[:,-1]]; assert len(ix)==len(f) and np.array_equal(ix['Total Area Chip'],f['Total Area']) and np.array_equal(ix['Maximum Inscribed Circle Radius'],f['Maximum Inscribed Circle Radius']) and np.array_equal(ix['Maximum Feature Radius'],f['Maximum Feature Radius']);flags[sp]=x['Average '+sp].isin(f.iloc[:,-1]);print(sp,len(f))
d=pd.DataFrame(dict(id=x.iloc[:,0],size=x.iloc[:,1],count=x.iloc[:,2],coverage=x.iloc[:,6]/100,rough=x.iloc[:,11],eri=x.iloc[:,13],pa=x.iloc[:,14],sa=x.iloc[:,15],gap=x.iloc[:,30],avg=x.iloc[:,26],q90=x.iloc[:,35],min_gap=x.iloc[:,29],rad=x.iloc[:,66],compact=x.iloc[:,44],ecc=x.iloc[:,51],extent=x.iloc[:,57],perim=x.iloc[:,4],valid=~bad,fig2=flags['PA']&flags['SA']))
d['countgroup']=np.minimum(d['count'],3);d['logpa']=np.log(d.pa);d['logsa']=np.log(d.sa);d['contrast']=d.logpa-d.logsa;d['logcount']=np.log2(d['count']);d['lograd']=np.log2(d.rad);d['loggap']=np.log2(d.gap);d['relgap']=d.loggap-np.log2(d['size']);d.to_csv(OUT/'designs.csv',index=False)
print('n both filtered',sum(d.valid&d.fig2),'n valid',sum(d.valid),'sha256',hashlib.sha256(p.read_bytes()).hexdigest())
# Within size, saturated nonlinear coverage and count by group; pooled shapes.
base='bs(coverage,df=5)*C(size)';count=base+'+C(countgroup)*C(size)';shape=count+'+bs(rough,df=4)+bs(lograd,df=4)+bs(compact,df=4)+bs(ecc,df=4)+bs(extent,df=4)'
coefs=[]
for label,s0 in [('all',d[d.valid]),('filtered',d[d.valid&d.fig2]),('include_shifted',d)]:
 for gap in ['gap','avg','q90','min_gap']:
  s=s0.copy();s['g']=np.log2(s[gap]);
  for model,cov in [('coverage',base),('count',count),('shape',shape)]:
   for y in ['logpa','logsa','contrast']:
    f=smf.ols(f'{y}~g+{cov}',s).fit(cov_type='HC3'); lo,hi=f.conf_int().loc['g'];coefs.append((label,gap,model,'all',y,len(s),f.params.g,lo,hi,f.rsquared))
  for sz,t in s.groupby('size'):
   for y in ['logpa','logsa','contrast']:
    f=smf.ols(f'{y}~g+bs(coverage,df=5)+C(countgroup)+bs(rough,df=4)+bs(lograd,df=4)+bs(compact,df=4)+bs(ecc,df=4)+bs(extent,df=4)',t).fit(cov_type='HC3');lo,hi=f.conf_int().loc['g'];coefs.append((label,gap,'shape',str(sz),y,len(t),f.params.g,lo,hi,f.rsquared))
c=pd.DataFrame(coefs,columns=['dataset','gap','model','size','outcome','n','beta','lo','hi','r2']);c.to_csv(OUT/'coefficients.csv',index=False)
print(c.query("dataset=='filtered' and gap=='gap' and model=='shape'").to_string(index=False))
# Cross-fitted residual analysis and predictive increment with random folds and held-out size/feature-count groups.
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures
s=d[d.valid&d.fig2].reset_index(drop=True).copy(); predictors=['coverage','size','logcount','rough','lograd','compact','ecc','extent']; ylist=['logpa','logsa','contrast'];
def learner():return HistGradientBoostingRegressor(max_iter=100,max_leaf_nodes=15,min_samples_leaf=30,l2_regularization=1,random_state=42)
k=KFold(5,shuffle=True,random_state=42); cross=[]; preds=[]; resid_y={y:s[y]-cross_val_predict(learner(),s[predictors],s[y],cv=k) for y in ylist}
for gap in ['gap','avg','q90','min_gap']:
 rg=np.log2(s[gap])-cross_val_predict(learner(),s[predictors],np.log2(s[gap]),cv=k)
 for y in ylist:
  f=smf.ols('ry~rg',pd.DataFrame(dict(ry=resid_y[y],rg=rg))).fit(cov_type='HC3');lo,hi=f.conf_int().loc['rg'];cross.append((gap,y,f.params.rg,lo,hi,np.std(rg)))
pd.DataFrame(cross,columns=['gap','outcome','beta','lo','hi','sd_resid_gap']).to_csv(OUT/'crossfit.csv',index=False)
print('crossfit',cross)
