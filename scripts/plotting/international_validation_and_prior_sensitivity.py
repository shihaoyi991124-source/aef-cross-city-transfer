"""Plot international comparisons and complete-range class-prior sensitivity."""
from pathlib import Path
import argparse,hashlib,json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import FuncNorm
from matplotlib.text import Text
import numpy as np
import pandas as pd

COLORS={'macro':'#276D84','expansion':'#A86228','R1':'#276D84','R4':'#A86228'}
SOURCES=['Shenzhen','Kunming','Wuhan','Xian','Beijing']
CODES=dict(zip(SOURCES,['SZ','KM','WH','XA','BJ']))
METHODS=['SINGLE_'+s for s in SOURCES]+['MEAN_SINGLE_METRICS','ENSEMBLE5','POOLED5','LOCAL_REFERENCE']
LABELS=['Shenzhen','Kunming','Wuhan',"Xi'an",'Beijing','Mean single-source','Ensemble5','POOLED5','Local reference']
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()

def style():
    plt.rcParams.update({'font.family':'Arial','font.size':7.5,'axes.titlesize':8.7,'axes.labelsize':7.3,'xtick.labelsize':7,'ytick.labelsize':7.3,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'savefig.dpi':400})

def export(fig,path):
    fig.canvas.draw();r=fig.canvas.get_renderer();clipped=[]
    for t in fig.findobj(Text):
        if not t.get_visible() or not t.get_text().strip():continue
        b=t.get_window_extent(r)
        if b.x0<-.5 or b.y0<-.5 or b.x1>fig.bbox.x1+.5 or b.y1>fig.bbox.y1+.5:clipped.append(t.get_text())
    assert not clipped,clipped
    fig.savefig(path.with_suffix('.pdf'),facecolor='white',metadata={'Author':''})
    fig.savefig(path.with_suffix('.png'),dpi=400,facecolor='white')
    fig.savefig(path.with_name(path.name+'_preview').with_suffix('.png'),dpi=150,facecolor='white')
    plt.close(fig)

def international(data_dir,out):
    performance=pd.read_csv(data_dir/'external_method_performance.csv')
    risk=pd.read_csv(data_dir/'international_risk_predictions_and_gaps.csv')
    risk=risk.loc[risk.weighting.eq('point_weight')&risk.status.eq('EXECUTED')].copy()
    assert all(len(risk.loc[risk.city.eq(c)&risk.risk_model.eq(m)])==5 for c in ['Johannesburg','FortWorth'] for m in ['R1','R4'])
    fig=plt.figure(figsize=(5.396,5.85),dpi=180,facecolor='white')
    gs=fig.add_gridspec(2,2,left=.20,right=.98,bottom=.17,top=.92,hspace=.53,wspace=.32,height_ratios=[1.1,1])
    axes=[fig.add_subplot(gs[i,j]) for i in range(2) for j in range(2)]
    for ax,city,panel in zip(axes[:2],['Johannesburg','FortWorth'],['(a)','(b)']):
        d=performance.loc[performance.city.eq(city)&performance.weighting.eq('point_weight')].set_index('method').loc[METHODS]
        assert len(d)==9 and d.n_seeds.eq(5).all()
        for metric,shift,marker,color in [('macro_f1',-.15,'o',COLORS['macro']),('expansion_f1',.15,'D',COLORS['expansion'])]:
            ax.errorbar(d[metric+'_mean'],np.arange(9)+shift,xerr=d[metric+'_std'],fmt=marker,ms=3.3,color=color,ecolor=color,elinewidth=.75,capsize=1.7,capthick=.65,lw=0)
        ax.set_yticks(np.arange(9),LABELS if city=='Johannesburg' else []);ax.set_ylim(8.6,-.7);ax.set_xlim(0,1.01)
        ax.set_xticks([0,.25,.5,.75,1],['0','.25','.50','.75','1'])
        ax.set_xlabel('F1 score');ax.grid(axis='x',lw=.35,color='#DCE3E6');ax.set_axisbelow(True)
        ax.set_title(panel+' '+('Fort Worth' if city=='FortWorth' else city),loc='left',pad=5)
        ax.axhline(4.5,color='#D4DDE0',lw=.55);ax.axhline(7.5,color='#D4DDE0',lw=.55)
    fig.legend(handles=[Line2D([],[],marker='o',color=COLORS['macro'],ls='none',ms=4,label='Macro-F1'),Line2D([],[],marker='D',color=COLORS['expansion'],ls='none',ms=3.7,label='Expansion-F1')],loc='upper center',bbox_to_anchor=(.59,.997),ncol=2,frameon=False,fontsize=7.5)
    offsets={
        'Johannesburg':{'Shenzhen':(4,-12),'Kunming':(4,6),'Wuhan':(-16,-12),'Xian':(4,6),'Beijing':(-13,6)},
        'FortWorth':{'Shenzhen':(2,17),'Kunming':(3,-13),'Wuhan':(5,2),'Xian':(-18,7),'Beijing':(-5,9)}}
    for ax,city,panel in zip(axes[2:],['Johannesburg','FortWorth'],['(c)','(d)']):
        ax.plot([0,.65],[0,.65],color='#7F8A90',lw=.8,ls='--',zorder=1)
        for model in ['R1','R4']:
            d=risk.loc[risk.city.eq(city)&risk.risk_model.eq(model)]
            assert len(d)==5 and d[['actual_mean_macro_gap','frozen_predicted_macro_gap']].notna().all().all()
            ax.scatter(d.actual_mean_macro_gap,d.frozen_predicted_macro_gap,s=19,marker='o',facecolors='white' if model=='R1' else COLORS[model],edgecolors=COLORS[model],linewidths=.8,zorder=3)
            if model=='R4':
                for row in d.itertuples(index=False):
                    ax.annotate(CODES[row.source_city],(row.actual_mean_macro_gap,row.frozen_predicted_macro_gap),xytext=offsets[city][row.source_city],textcoords='offset points',fontsize=6.8,color='#344752',zorder=4)
        ax.set_xlim(0,.65);ax.set_ylim(0,.65);ax.set_aspect('equal',adjustable='box')
        ax.set_xticks([0,.2,.4,.6]);ax.set_yticks([0,.2,.4,.6]);ax.grid(lw=.3,color='#E0E6E8');ax.set_axisbelow(True)
        ax.set_xlabel('Observed mean Macro-F1 gap')
        if city=='Johannesburg':ax.set_ylabel('Predicted mean Macro-F1 gap')
        ax.set_title(panel+' '+('Fort Worth' if city=='FortWorth' else city)+' | R1 / R4',loc='left',pad=6)
    fig.legend(handles=[Line2D([],[],marker='o',mfc='white',mec=COLORS['R1'],ls='none',ms=4.2,label='R1: predicted-class distance'),Line2D([],[],marker='o',mfc=COLORS['R4'],mec=COLORS['R4'],ls='none',ms=4.2,label='R4: predictive entropy')],loc='lower center',bbox_to_anchor=(.55,.01),ncol=1,frameon=False,fontsize=7.3,labelspacing=.35)
    export(fig,out/'Figure7')
    performance.loc[performance.city.isin(['Johannesburg','FortWorth'])&performance.weighting.eq('point_weight')].to_csv(out/'Figure7_performance_source.csv',index=False,float_format='%.17g')
    risk.to_csv(out/'Figure7_risk_source.csv',index=False,float_format='%.17g')
    return {'performance_rows':18,'risk_directions':20,'risk_axes_limits':[0,.65],'performance_axes_limits':[0,1.01],'SD':'five seeds; mean-single-source summarized within seed','fit_calls':0,'all_values_loaded_from_saved_results':True}

def sensitivity(data_dir,out):
    data=pd.read_csv(data_dir/'class_prior_sensitivity_runs.csv')
    d=data.loc[data.model.eq('XGBoost')&data.scenario_type.eq('HYPOTHETICAL')]
    grouped=d.groupby(['source_city','target_city','scenario_prior_class2','scenario_prior_class1'],as_index=False).target_normalized_macro_gap.mean()
    directions=[(s,t) for t in SOURCES for s in SOURCES if s!=t]
    exp=[.01,.05,.10,.20,.3333333333];grids=[]
    for share in [.25,.5,.75]:
        grid=np.empty((20,5))
        for y,(source,target) in enumerate(directions):
            for x,prior in enumerate(exp):
                row=grouped.loc[grouped.source_city.eq(source)&grouped.target_city.eq(target)&np.isclose(grouped.scenario_prior_class2,prior)&np.isclose(grouped.scenario_prior_class1,(1-prior)*share)]
                assert len(row)==1;grid[y,x]=row.target_normalized_macro_gap.iloc[0]
        grids.append(grid)
    values=np.stack(grids);low=float(values.min());high=float(values.max());assert low<0<high
    width=.03;neg=np.arcsinh(-low/width);pos=np.arcsinh(high/width)
    def forward(x):
        x=np.asarray(x);return .5+.5*np.where(x<0,np.arcsinh(x/width)/neg,np.arcsinh(x/width)/pos)
    def inverse(y):
        z=(np.asarray(y)-.5)*2;return width*np.sinh(np.where(z<0,z*neg,z*pos))
    norm=FuncNorm((forward,inverse),vmin=low,vmax=high,clip=False)
    assert np.allclose(norm([low,0,high]),[0,.5,1],rtol=0,atol=1e-12)
    assert np.allclose(norm.inverse(norm(values.ravel())).reshape(values.shape),values,rtol=0,atol=1e-12)
    fig=plt.figure(figsize=(5.396,5.8),dpi=180,facecolor='white')
    gs=fig.add_gridspec(1,3,left=.265,right=.98,bottom=.23,top=.89,wspace=.12)
    for i,(share,grid) in enumerate(zip([25,50,75],grids)):
        ax=fig.add_subplot(gs[0,i]);im=ax.imshow(grid,cmap='RdBu_r',norm=norm,aspect='auto',interpolation='nearest')
        ax.set_title(f'Built share = {share}%',fontsize=8,pad=6)
        ax.set_xticks(range(5),['1','5','10','20','33.3']);ax.tick_params(axis='x',labelsize=6.7)
        ax.set_yticks(range(20),[("Xi'an" if s=='Xian' else s)+' → '+("Xi'an" if t=='Xian' else t) for s,t in directions] if i==0 else [])
        ax.tick_params(axis='y',length=0,labelsize=7)
        ax.set_xticks(np.arange(-.5,5),minor=True);ax.set_yticks(np.arange(-.5,20),minor=True);ax.grid(which='minor',color='white',lw=.3);ax.tick_params(which='minor',length=0)
    cax=fig.add_axes((.265,.11,.69,.026));ticks=sorted(set([low,0]+[v for v in [.025,.05,.1,.2,.4] if low<v<high]+[high]))
    cb=fig.colorbar(im,cax=cax,orientation='horizontal',ticks=ticks)
    cb.ax.set_xticklabels([f'{v:.3f}' if v in [low,high] else f'{v:g}' for v in ticks]);cb.ax.tick_params(labelsize=6.5)
    cb.set_label('Target reference − transfer Macro-F1 (asinh color scale)',fontsize=7.2,labelpad=4)
    fig.text(.625,.18,'Hypothetical expansion prior (%)',ha='center',fontsize=7.5)
    fig.suptitle('Class-prior sensitivity of transfer gaps',fontsize=9,y=.987)
    fig.text(.625,.94,'XGBoost · AEF-192 · five-seed means',ha='center',fontsize=7.5)
    export(fig,out/'FigureS21')
    np.save(out/'FigureS21_exact_cell_values.npy',values,allow_pickle=False)
    return {'cells':int(values.size),'actual_minimum':low,'actual_maximum':high,'normalized_extrema':[float(norm(low)),float(norm(high))],'clipped_cells':0,'normalization':'zero-centered piecewise asinh','asinh_width':width,'built_shares':[.25,.5,.75],'source_bytes_sha256':sha(data_dir/'class_prior_sensitivity_runs.csv'),'cell_values_bytes_sha256':hashlib.sha256(values.tobytes()).hexdigest()}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data-dir',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True);args=p.parse_args();args.output_dir.mkdir(parents=True,exist_ok=True);style()
    a=international(args.data_dir,args.output_dir);b=sensitivity(args.data_dir,args.output_dir)
    (args.output_dir/'PLOT_CHECKS.json').write_text(json.dumps({'Figure7':a,'FigureS21':b,'script_sha256':sha(Path(__file__))},indent=2),encoding='utf-8')
    print(json.dumps({'Figure7':a,'FigureS21':b},indent=2))
