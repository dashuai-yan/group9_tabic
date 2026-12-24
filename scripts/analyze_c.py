"""TabICL E2/E3 tables, verified pairing and publication figures (no synthetic data)."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt, font_manager
from matplotlib.ticker import ScalarFormatter
import numpy as np
import pandas as pd

NAMES=['vehicle','segment','churn','dry_bean_dataset','BNG(cmc)']
LEVELS=[1,2,4,8,16,32]
PAPER=[0.,.10,.44,.61,.72,.75]  # Qu et al., ICML 2025, Figure H.1(b), mean relative gain (%)
COLORS=['#1D57B8','#008579','#B7521B','#7857A2','#253D5A']
MARKS=['o','s','^','D','P']
LABELS=['vehicle','segment','churn','Dry Bean','BNG(cmc)']
NAVY='#142E4D'
fonts={f.name for f in font_manager.fontManager.ttflist}
font=next((f for f in ('Microsoft YaHei','Noto Sans CJK SC','SimHei','Arial Unicode MS') if f in fonts),'DejaVu Sans')
cn=font!='DejaVu Sans'
plt.rcParams.update({'font.family':font,'font.size':12,'axes.unicode_minus':False,
                     'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#ABC0D4',
                     'axes.labelcolor':NAVY,'text.color':NAVY,'xtick.color':NAVY,'ytick.color':NAVY})


def load(path,exp,env):
    raw=pd.read_csv(path/f'{exp}.csv')
    df=raw[raw.status=='success'].drop_duplicates('run_id',keep='last').reset_index(drop=True)
    notes=pd.json_normalize(df.notes.map(json.loads))
    df=pd.concat([df,notes],axis=1)
    assert df.machine.eq(env['machine']).all() and df.timing.eq(env['mode']).all()
    assert df.groupby('dataset').data.nunique().max()==1
    assert df.accuracy.between(0,1).all() and (df.predict_time>0).all()
    assert df.groupby(['dataset','seed','n_train']).subset.nunique().max()==1
    assert (df.loc[(df.variant=='base') | (df.E==4),'actual']==df.loc[(df.variant=='base') | (df.E==4),'E']).all()
    for r in df.itertuples():
        a=np.array(r.trials,dtype=float)
        assert len(a)==(3 if env['mode']=='warm1_median3' else 1)
        assert np.allclose(np.nanmedian(a[:,:2],axis=0),[r.fit_time,r.predict_time])
        assert np.isclose(a[0,3],r.accuracy)
        if pd.notna(r.peak_mem):
            assert np.isclose(np.median(a[:,2]),r.peak_mem)
    keys=['dataset','n_train','E','variant']
    assert df.groupby(keys).seed.apply(lambda x:sorted(x)==[0,1,2]).all(), 'Incomplete triplets'
    if exp=='E2':
        assert set(df.dataset)==set(NAMES)
        assert len(df)==(81 if env['cap']==32768 else 78), 'Incomplete E2'
    else:
        assert set(df.dataset)==set(NAMES[:3]) and len(df)==108, 'Incomplete E3'
    print(exp,len(df),'complete unique runs,',len(raw)-len(df),'failed or repeated rows retained')
    return df


def summarize(df,keys):
    return df.groupby(keys,sort=False).agg(
        seeds=('seed','size'),actual_E=('actual','first'),accuracy=('accuracy','mean'),
        sd=('accuracy','std'),fit_s=('fit_time','median'),predict_s=('predict_time','median'),
        peak_MiB=('peak_mem','median')).reset_index()


def save(fig,path):
    fig.savefig(path,dpi=200,bbox_inches='tight',facecolor='white',pad_inches=.16)
    plt.close(fig)


def series(path,g,metric,title,ylabel,log=False):
    fig,ax=plt.subplots(figsize=(9.6,4.7))
    for i,name in enumerate(NAMES):
        d=g[g.dataset==name].sort_values('n_train')
        y=d[metric].to_numpy()
        if metric=='accuracy':
            y=100*y
            ax.errorbar(d.n_train,y,yerr=100*d.sd,capsize=3,lw=1.3,fmt='none',color=COLORS[i])
        ax.plot(d.n_train,y,marker=MARKS[i],ms=6,lw=2.1,color=COLORS[i],label=LABELS[i])
    ax.set_xscale('log',base=2)
    ticks=256*2**np.arange(8)
    ax.set_xticks(ticks,[f'{t:,}' for t in ticks])
    if log:
        ax.set_yscale('log')
        ax.set_yticks([.25,.5,1,2,4,8,16,32,64],[str(x) for x in [.25,.5,1,2,4,8,16,32,64]])
    ax.set_xlabel('训练样本数（对数刻度）' if cn else 'Training rows (log scale)')
    ax.set_ylabel(ylabel)
    ax.set_title(title,loc='left',pad=36,fontsize=16,fontweight='bold')
    ax.grid(axis='y',color='#DEE6F0',lw=.8)
    ax.set_axisbelow(True)
    ax.legend(loc='lower left',bbox_to_anchor=(0,1.005),ncol=5,fontsize=10.5,frameon=False,borderaxespad=0)
    save(fig,path)


def main(path):
    env=json.loads((path/'environment.json').read_text('utf-8'))
    a=load(path,'E2',env)
    b=load(path,'E3',env)
    assert pd.concat([a,b]).groupby('dataset').data.nunique().max()==1
    e2=summarize(a,['dataset','n_train'])
    e3=summarize(b,['dataset','E','variant'])
    def export(d,name):
        d.to_csv(path/name,index=False,float_format='%.9f',encoding='utf-8-sig')
    export(e2,'E2_summary.csv')
    export(e3,'E3_summary.csv')
    base=b[b.variant=='base']
    paired=base.pivot(index=['dataset','seed'],columns='E',values='accuracy')[LEVELS]
    relative=(paired.div(paired[1],axis=0)-1)*100
    summary=pd.DataFrame({'E':LEVELS,'accuracy_pct':paired.mean().values*100,
        'delta_pp':(paired.mean()-paired[1].mean()).values*100,
        'relative_pct':relative.mean().values,'paper_H1b_pct':PAPER,
        'predict_s':base.groupby('E').predict_time.median().reindex(LEVELS).values})
    export(summary,'E3_ensemble.csv')
    compare=b[b.variant!='base'].merge(base[['dataset','seed','E','subset','accuracy','predict_time']],
        on=['dataset','seed','E','subset'],how='left',validate='many_to_one',suffixes=('','_base'))
    assert compare.accuracy_base.notna().all()
    compare['delta_pp']=100*(compare.accuracy-compare.accuracy_base)
    switches=compare.groupby(['E','variant','dataset']).agg(
        actual_E=('actual','first'),base_acc=('accuracy_base','mean'),acc=('accuracy','mean'),
        delta_pp=('delta_pp','mean'),delta_sd_pp=('delta_pp','std'),predict_s=('predict_time','median')).reset_index()
    export(switches,'E3_ablation.csv')
    series(path/'E2_accuracy.png',e2,'accuracy','训练样本量与测试准确率（均值 ± 1 个标准差）' if cn else 'Learning curves (mean ± 1 SD)','准确率 (%)' if cn else 'Accuracy (%)')
    series(path/'E2_predict.png',e2,'predict_s','训练样本量与整批测试集预测耗时' if cn else 'Full test prediction time','预测耗时（秒，对数刻度）' if cn else 'Time (s, log scale)',True)
    if e2.peak_MiB.notna().all():
        series(path/'E2_memory.png',e2,'peak_MiB','训练样本量与峰值显存' if cn else 'Peak GPU memory','峰值显存 (MiB)' if cn else 'Peak memory (MiB)')
    fig,axes=plt.subplots(1,3,figsize=(12.5,4.05),layout='constrained')
    for i,(ax,name) in enumerate(zip(axes,NAMES[:3])):
        d=e3[(e3.variant=='base')&(e3.dataset==name)].sort_values('E')
        ax.plot(d.predict_s,d.accuracy*100,marker=MARKS[i],color=COLORS[i],lw=1.8,ms=7)
        ax.set_title(name,loc='left',fontweight='bold',fontsize=15)
        ax.set_xscale('log',base=2)
        ax.xaxis.set_major_formatter(ScalarFormatter())
        ax.grid(axis='y',color='#DEE6F0')
        ax.set_ylim(d.accuracy.min()*100-.22,d.accuracy.max()*100+.22)
        ax.margins(x=.16)
        ax.set_xlabel('预测耗时（秒，对数刻度）' if cn else 'Prediction (s, log scale)')
        if i==0:
            ax.set_ylabel('准确率 (%)' if cn else 'Accuracy (%)')
        for r in d.itertuples():
            ax.annotate(str(r.E),(r.predict_s,100*r.accuracy),xytext=(0,10 if r.E not in (2,8,32) else -17),
                        textcoords='offset points',ha='center',fontsize=11,color=COLORS[i],fontweight='bold')
    fig.suptitle('不同集成次数下的精度与预测耗时（点旁数字为集成次数）' if cn else 'Accuracy and latency by ensemble size',fontweight='bold',fontsize=16)
    save(fig,path/'E3_tradeoff.png')
    fig,ax=plt.subplots(figsize=(8,4.1))
    for key,c,lab in [('paper_H1b_pct',NAVY,'论文 H.1(b)，171 个任务' if cn else 'Paper, 171 tasks'),('relative_pct',COLORS[1],'本组，3 个任务' if cn else 'Our 3 tasks')]:
        ax.plot([str(i) for i in LEVELS],summary[key],color=c,label=lab,lw=2.3,marker='o')
    ax.axhline(0,lw=.7,color='#7A8FA7')
    ax.legend(frameon=False,loc='upper left',fontsize=10.5)
    ax.set_ylabel('相对准确率变化 (%)' if cn else 'Relative change (%)')
    ax.set_xlabel('集成次数 E' if cn else 'Ensemble size')
    ax.set_ylim(-.15,.93)
    ax.grid(axis='y',color='#DEE6F0')
    ax.set_title('相对单次预测的准确率变化' if cn else 'Accuracy relative to E = 1',loc='left',fontweight='bold',pad=12)
    save(fig,path/'E3_paper.png')
    print(summary.round(4).to_string(index=False))


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--dir',type=Path,default=Path('results/c_local'))
    main(ap.parse_args().dir)
