"""Vector figures sized for the journal manuscript."""
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parent/'results'; F=R.parent.parent/'figures'; F.mkdir(exist_ok=True)
c=pd.read_csv(R/'coefficients.csv',dtype={'size':str});m=pd.read_csv(R/'pair_summary.csv',dtype={'size':str});r=pd.read_csv(R/'match_robust.csv',dtype={'size':str})
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'axes.labelsize':10,'xtick.labelsize':9.5,'ytick.labelsize':10,'legend.fontsize':9.5})
colors=['#0072B2','#B34B00','#303030'];markers=['o','s','D']; ys=['logpa','logsa','contrast']; labs=['P. aeruginosa','S. aureus','Log species ratio']
def setup(ax,labels,letter,xlabel):
    ax.set_yticks(range(len(labels)),labels); ax.invert_yaxis();ax.axvline(0,c='.6',lw=.9,zorder=0);ax.set_xlabel(xlabel);ax.text(-.30,1.04,letter,transform=ax.transAxes,fontweight='bold',fontsize=12,ha='right',va='bottom');ax.margins(y=.2)
def ebar(ax,t,j,k,color,marker,label=None,field='beta'):
    v=t[field];ax.errorbar(v,j+(k-1)*.20,xerr=[[v-t.lo],[t.hi-v]],fmt=marker,color=color,ms=5,capsize=2,lw=1.2,label=label)
fig,ax=plt.subplots(2,1,figsize=(6.35,5.1));fig.subplots_adjust(left=.30,right=.975,bottom=.13,top=.91,hspace=.94)
for j,model in enumerate(['coverage','count','shape']):
    for k,y in enumerate(ys):
        t=c.query("dataset=='filtered' and gap=='gap' and size=='all' and model==@model and outcome==@y").iloc[0];ebar(ax[0],t,j,k,colors[k],markers[k],labs[k] if j==0 else None)
setup(ax[0],['Coverage + size','+ Feature count','+ Shape / roughness'],'a','Change in log fluorescence per doubling of gap radius')
ax[0].legend(loc='lower center',bbox_to_anchor=(.35,1.03),ncol=3,frameon=False,handletextpad=.3,columnspacing=.7)
for j,size in enumerate(['10','20','28']):
    for k,g in enumerate(['gap','avg','q90']):
        t=c.query("dataset=='filtered' and gap==@g and size==@size and model=='shape' and outcome=='contrast'").iloc[0];ebar(ax[1],t,j,k,['#303030','#00845C','#A6578B'][k],markers[k],['Maximum','Mean','90th percentile'][k] if j==0 else None)
setup(ax[1],['10 µm','20 µm','28 µm'],'b','Change in log species ratio per doubling of gap radius');ax[1].legend(loc='lower center',bbox_to_anchor=(.45,1.03),ncol=3,frameon=False,handletextpad=.3,columnspacing=.9)
fig.savefig(F/'Fig1.pdf',metadata={'Author':'','Creator':'Matplotlib'});plt.close(fig)
fig,ax=plt.subplots(2,1,figsize=(6.35,5.2));fig.subplots_adjust(left=.30,right=.975,bottom=.13,top=.91,hspace=.85)
for j,size in enumerate(['all','10','20','28']):
    for k,y in enumerate(ys):
        t=m.query('size==@size and outcome==@y').iloc[0];ebar(ax[0],t,j,k,colors[k],markers[k],labs[k] if j==0 else None,'mean')
setup(ax[0],['All (387)','10 µm (154)','20 µm (139)','28 µm (94)'],'a','Log fluorescence difference (larger − smaller gap)');ax[0].legend(loc='lower center',bbox_to_anchor=(.35,1.03),ncol=3,frameon=False,handletextpad=.3,columnspacing=.7)
for j,(_,t) in enumerate(r.query("size=='all'").iterrows()):
    v=t['mean'];ax[1].errorbar(v,j,xerr=[[v-t.lo],[t.hi-v]],fmt='o',color='#303030',capsize=2,lw=1.2);ax[1].text(.004,j,f'{int(t.n)} pairs',va='center',fontsize=9)
setup(ax[1],['1% / 0.75 / 1.10','2% / 1.00 / 1.15','3% / 1.25 / 1.15','2% / 1.00 / 1.25'],'b','Log species ratio difference (larger − smaller gap)');ax[1].set_xlim(-.22,.065)
fig.savefig(F/'Fig2.pdf',metadata={'Author':'','Creator':'Matplotlib'});plt.close(fig)
