from pathlib import Path
import numpy as np,pandas as pd
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
A=Path(__file__).resolve().parent; R=A/'results'; P=A.parent; F=P/'figures';F.mkdir(exist_ok=True)
c=pd.read_csv(R/'coefficients.csv',dtype={'size':str});m=pd.read_csv(R/'pair_summary.csv',dtype={'size':str});p=pd.read_csv(R/'prediction_hgb.csv',dtype={'fold':str});r=pd.read_csv(R/'match_robust.csv',dtype={'size':str});z=pd.read_csv(R/'crossfit.csv');q=pd.read_csv(R/'prediction.csv',dtype={'fold':str});d=pd.read_csv(R/'designs.csv');s=d[d.valid&d.fig2];pairs=pd.read_csv(R/'pairs.csv');
assert len(s)==2091 and len(pairs)==387 and len(set(pairs.id_low)|set(pairs.id_high))==774
assert np.allclose(c.query("dataset=='filtered' and gap=='gap' and model=='shape'").pivot(index='size',columns='outcome',values='beta').eval('logpa-logsa'),c.query("dataset=='filtered' and gap=='gap' and model=='shape'").pivot(index='size',columns='outcome',values='beta').contrast)
assert (pairs.dc.abs()<=.020000000001).all() and (pairs.distance<=1.000000000001).all()
from scipy.stats import chi2
sz=pd.read_csv(R/'size_robust.csv').query("dataset=='filtered' and spec=='main'"); b=sz.beta.to_numpy(); w=1/sz.se.to_numpy()**2; Q=np.sum(w*(b-np.sum(w*b)/w.sum())**2);pv=chi2.sf(Q,2)
print('heterogeneity',Q,pv)
fmt=lambda x:f'{x:.3f}'
ci=lambda t:f'{t.beta:.3f} [{t.lo:.3f}, {t.hi:.3f}]'
mac={}
for model,tag in [('coverage','Cov'),('count','Count'),('shape','Full')]:
 for y,yt in [('logpa','Pa'),('logsa','Sa'),('contrast','Ratio')]:
  t=c.query("dataset=='filtered' and gap=='gap' and size=='all' and model==@model and outcome==@y").iloc[0];mac[tag+yt]=ci(t)
for sz0,szn in [('10','Ten'),('20','Twenty'),('28','TwentyEight')]:
 t=c.query("dataset=='filtered' and gap=='gap' and size==@sz0 and model=='shape' and outcome=='contrast'").iloc[0];mac['Size'+szn]=ci(t)
for g,gn in [('gap','Max'),('avg','Mean'),('q90','Qninety'),('min_gap','Min')]:
 t=c.query("dataset=='filtered' and gap==@g and size=='all' and model=='shape' and outcome=='contrast'").iloc[0];mac['Gap'+gn]=ci(t);t=z.query("gap==@g and outcome=='contrast'").iloc[0];mac['Cross'+gn]=ci(t)
for lbl,ln in [('all','All'),('include_shifted','AllShifted')]:
 t=c.query("dataset==@lbl and gap=='gap' and size=='all' and model=='shape' and outcome=='contrast'").iloc[0];mac[ln+'Ratio']=ci(t)
for sz0,szn in [('all','All'),('10','Ten'),('20','Twenty'),('28','TwentyEight')]:
 for y,yt in [('logpa','Pa'),('logsa','Sa'),('contrast','Ratio')]:
  t=m.query('size==@sz0 and outcome==@y').iloc[0];mac['Pair'+szn+yt]=f'{t["mean"]:.3f} [{t.lo:.3f}, {t.hi:.3f}]'
mac['HetQ']=f'{Q:.2f}';mac['PairGap']=f'{100*(2**pairs.dg.mean()-1):.1f}';mac['PairRatioPct']=f'{100*(1-np.exp(pairs.contrast.mean())):.1f}';mac['PairTenPct']=f'{100*(1-np.exp(pairs.query("size==10").contrast.mean())):.1f}';
mac['RawPa']=f'{s.gap.corr(s.pa,method="spearman"):.3f}';mac['RawSa']=f'{s.gap.corr(s.sa,method="spearman"):.3f}';mac['RawTogether']=f'{s.pa.corr(s.sa,method="spearman"):.3f}'
(P/'numbers.tex').write_text('\n'.join(chr(92)+'newcommand{'+chr(92)+k+'}{'+v+'}' for k,v in mac.items())+'\n')
# Print main prediction table in fixed order
lines=[]
for mode,label in [('random','Random five-fold'),('held_size','Held-out size'),('held_count','Held-out count group')]:
 vals=[p.query("split==@mode and model==@model and fold=='pooled'").iloc[0].r2 for model in ['base','base+gap','base+relative_gap']];vv=[q.query("split==@mode and model==@model and outcome=='contrast' and fold=='pooled'").iloc[0].r2 for model in ['base','base+gap','coverage','coverage+gap']];lines.append(label+' & '+' & '.join(fmt(x) for x in vals+vv)+r' \\')
(P/'prediction_table.tex').write_text('\n'.join(lines)+'\n'+chr(92)+'bottomrule\n')
lines=[]
for _,t in r.query("size=='all'").iterrows():lines.append(f'{t.coverage_tol*100:.0f} & {t.shape_tol:.2f} & {t.gap_ratio:.2f} & {t.n:d} & {t["mean"]:.3f} [{t.lo:.3f}, {t.hi:.3f}]'+r' \\')
(P/'match_table.tex').write_text('\n'.join(lines)+'\n'+chr(92)+'bottomrule\n')
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'figure.dpi':160});fig,ax=plt.subplots(1,2,figsize=(10,4.1),layout='constrained');colors=['#0072B2','#D55E00','#333333'];ys=['logpa','logsa','contrast'];labels=['P. aeruginosa','S. aureus','Log ratio']
for j,sz0 in enumerate(['all','10','20','28']):
 for k,y in enumerate(ys):
  t=m.query('size==@sz0 and outcome==@y').iloc[0];v=t['mean'];ax[0].errorbar(v,j+(k-1)*.18,xerr=[[v-t.lo],[t.hi-v]],fmt='o',color=colors[k],label=labels[k] if j==0 else None,capsize=2)
ax[0].set_yticks(range(4),['All (387)','10 µm (154)','20 µm (139)','28 µm (94)']);ax[0].invert_yaxis();ax[0].axvline(0,color='.6');ax[0].set_xlabel('Log fluorescence difference (wide − narrow)');ax[0].set_title('A   Non-overlapping geometry pairs',loc='left',fontweight='bold');ax[0].legend(frameon=False,loc='upper center',bbox_to_anchor=(.5,-.20),ncol=3,fontsize=8)
for j,(_,t) in enumerate(r.query("size=='all'").iterrows()):
 v=t['mean'];ax[1].errorbar(v,j,xerr=[[v-t.lo],[t.hi-v]],fmt='o',color='#333333',capsize=2);ax[1].text(.01,j,str(int(t.n))+' pairs',va='center',fontsize=9)
ax[1].set_yticks(range(4),['1% / 0.75 / 1.10','2% / 1.00 / 1.15','3% / 1.25 / 1.15','2% / 1.00 / 1.25']);ax[1].invert_yaxis();ax[1].axvline(0,color='.6');ax[1].set_xlim(-.22,.075);ax[1].set_xlabel('Log ratio difference (wide − narrow)');ax[1].set_title('B   Sensitivity to matching tolerances',loc='left',fontweight='bold');fig.savefig(F/'figure2.pdf');plt.close(fig)
import shutil;shutil.copyfile(R/'figure1.pdf',F/'figure1.pdf')
