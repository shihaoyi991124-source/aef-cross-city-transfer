"""Draw the final framework and geographic context using executed drawing functions."""

from pathlib import Path
import argparse,hashlib,importlib.util,json,sys,time
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.text import Text
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'scripts/research/scripts/paper_figures'),
              str(ROOT/'scripts/research/scripts/figures'),
              str(ROOT/'third_party/scipilot_plot_helpers')]
import figure1_framework_stage17b as prior
import figure1_framework_stage17b_r as reflow
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
inputs={}
ROLES={'Development':('#276D84','o'),'Original external':('#A86228','D'),
       'International external':('#7A4E9B','s')}
def protect(p):
    inputs[str(Path(p))]=sha(p)
    return Path(p)

def check_text(fig):
    fig.canvas.draw();r=fig.canvas.get_renderer();canvas=fig.bbox
    texts=list(fig.texts)
    for ax in fig.axes:
        texts.extend([*ax.texts,ax.title,ax._left_title,ax._right_title])
        if ax.axison:texts.extend([ax.xaxis.label,ax.yaxis.label,*ax.get_xticklabels(),*ax.get_yticklabels()])
        if ax.get_legend() is not None:texts.extend(ax.get_legend().get_texts())
    texts=[t for t in texts if t.get_visible() and t.get_text().strip()]
    clipped=[];overlap=[]
    for i,t in enumerate(texts):
        a=t.get_window_extent(r)
        if a.x0<canvas.x0-.5 or a.y0<canvas.y0-.5 or a.x1>canvas.x1+.5 or a.y1>canvas.y1+.5:clipped.append(t.get_text())
        for u in texts[i+1:]:
            b=u.get_window_extent(r)
            if min(a.x1,b.x1)-max(a.x0,b.x0)>1 and min(a.y1,b.y1)-max(a.y0,b.y0)>1:
                overlap.append([t.get_text(),u.get_text()])
    return {'clipped_text':clipped,'overlapping_text':overlap}

def save(fig,name):
    audit=check_text(fig)
    assert not audit['clipped_text'] and not audit['overlapping_text'],audit
    fig.savefig(OUT/(name+'.pdf'),facecolor='white',metadata={'Author':''})
    fig.savefig(OUT/(name+'.png'),dpi=400,facecolor='white')
    fig.savefig(OUT/(name+'_preview.png'),dpi=125,facecolor='white')
    audit['native_inches']=fig.get_size_inches().tolist()
    plt.close(fig)
    return audit

def framework():
    plt.rcParams.update({'font.family':'Arial','pdf.fonttype':42,'svg.fonttype':'none'})
    prior.txt=reflow.txt
    fig=plt.figure(figsize=(15.2,9.9),dpi=150,facecolor='white')
    ax=fig.add_axes((0,1.8/9.9,1,8.1/9.9));ax.set(xlim=(0,1520),ylim=(20,830),aspect='equal');ax.axis('off')
    for x in (356,684,1148):prior.rule(ax,x,108,x,728,color='#E0E5E7',width=.8,z=0)
    for x1,x2 in ((45,344),(369,672),(696,1136),(1160,1480)):
        prior.rule(ax,x1,746,x2,746,color=prior.DEV if x1<1140 else prior.EXT,width=1.3)
    for x1,x2 in ((344,369),(672,696),(1136,1160)):prior.arrow(ax,x1,746,x2,746,width=1,head=8)
    reflow._draw_reflowed(ax,prior.benchmark,reflow._benchmark_offset)
    reflow._draw_reflowed(ax,reflow.directed_transfer,reflow._transfer_offset)
    reflow._draw_reflowed(ax,prior.diagnosis_and_mitigation,reflow._diagnosis_offset)
    reflow._draw_reflowed(ax,prior.external_evaluation,reflow._external_offset)
    for t in ax.texts:
        if t.get_text()=='Frozen external test':t.set_text('Original external test')
        if t.get_text()=='Gap association':t.set_position((t.get_position()[0]-24,t.get_position()[1]))
    roles=fig.add_axes((.03,.025,.94,.23));roles.set(xlim=(0,3),ylim=(0,1));roles.axis('off')
    blocks=[('Development (5)','Shenzhen, Kunming, Wuhan,\nXi\'an and Beijing','20 directed development transfers'),
            ('Original external (2)','Chengdu and Hangzhou','Risk/predictions fixed before reveal'),
            ('International external (2)','Johannesburg (South Africa)\nFort Worth (United States)','Staged JH; pre-label freeze in FTW')]
    for i,(title,cities,note) in enumerate(blocks):
        color,marker=list(ROLES.values())[i]
        roles.add_patch(Rectangle((i+.01,.02),.97,.92,facecolor='#F7F9FA',edgecolor='#CAD3D8',lw=.8))
        roles.plot(i+.075,.77,marker=marker,markersize=8,mfc='white',mec=color,mew=1.4)
        roles.text(i+.13,.77,title,fontsize=19,color=color,weight='bold',va='center')
        roles.text(i+.065,.50,cities,fontsize=18,color=prior.INK,va='center',linespacing=1.35)
        roles.text(i+.065,.19,note,fontsize=17.2,color=prior.MUTED,va='center')
    return save(fig,'Figure1')
def geographic():
    s3.configure_style()
    plt.rcParams.update({'font.family':'Arial','font.size':9.5,'axes.titlesize':10,'axes.labelsize':8.5,'xtick.labelsize':8.5,'ytick.labelsize':8.5,'pdf.fonttype':42})
    meta=s3.validate_metadata();paths=s3.resolve_rasters(meta)
    for p in paths.values():protect(p)
    samples,sample_qa=s3.load_samples();arrays,raster_qa=s3.read_and_validate_rasters(meta,paths)
    china,points=s3.load_locator()
    cities=pd.read_csv(ROOT/'results/final_figures/nine_city_locator.csv')
    oldxy=cities[['City','Longitude','Latitude']].copy()
    cities['Role']=cities.Role.replace({'Post-review external':'International external'})
    assert oldxy.equals(cities[['City','Longitude','Latitude']])
    assert cities.groupby('Role').size().to_dict()=={'Development':5,'International external':2,'Original external':2}
    cities.to_csv(OUT/'Figure2_nine_city_locator_source_v2.csv',index=False)
    adm=gpd.read_file('zip://'+str(s3.NATURAL_EARTH))
    robin='+proj=robin +lon_0=0 +datum=WGS84 +units=m +no_defs'
    world=adm.loc[adm.adm0_a3.ne('ATA')].to_crs(robin)
    invalid=world.loc[~world.is_valid]
    geometry_repairs=[{'feature_name':str(row['name']),'adm0_a3':str(row['adm0_a3']),'operation':'make_valid on derived display context only; original archive unchanged'} for _,row in invalid.iterrows()]
    if len(invalid):world.loc[~world.is_valid,'geometry']=world.loc[~world.is_valid].geometry.make_valid()
    assert world.is_valid.all(),'Context validity repair failed'
    print('Merging context polygons to suppress political borders',flush=True)
    start=time.monotonic();land=world.geometry.union_all().simplify(5000,preserve_topology=True)
    assert land.is_valid
    # Remove the exterior of CHN polygons, which otherwise mixes national outlines
    # with province lines. Retain only shared internal province boundaries.
    china_outline=china.geometry.union_all().boundary
    inside_lines=china.geometry.boundary.union_all().difference(china_outline.buffer(1e-7))
    view=box(*[s3.LOCATOR_VIEW[0],s3.LOCATOR_VIEW[2],s3.LOCATOR_VIEW[1],s3.LOCATOR_VIEW[3]])
    nearby=adm.loc[adm.intersects(view)]
    local_land=nearby.geometry.union_all()
    assert local_land.is_valid
    print('Context geometry prepared',round(time.monotonic()-start,2),'seconds',flush=True)
    trans=Transformer.from_crs(4326,robin,always_xy=True)
    fig=plt.figure(figsize=(7.48,9.8),dpi=180,facecolor='white')
    globe=fig.add_axes((.035,.790,.585,.18));detail=fig.add_axes((.647,.790,.327,.18))
    gpd.GeoSeries([land],crs=robin).plot(ax=globe,color='#D6DFE2',edgecolor='none')
    globe.set(xlim=(-17200000,17200000),ylim=(-6700000,9100000),aspect='equal');globe.set_anchor('E');globe.axis('off')
    globe.set_title('(a) Nine-city geographic context',loc='left',fontsize=10,pad=4)
    for row in cities.itertuples(index=False):
        color,marker=ROLES[row.Role];x,y=trans.transform(row.Longitude,row.Latitude)
        globe.scatter(x,y,s=31,marker=marker,facecolor='white',edgecolor=color,lw=1.05,zorder=4)
        if row.City in ['Johannesburg','Fort Worth']:
            label='Johannesburg\nSouth Africa' if row.City=='Johannesburg' else 'Fort Worth\nUnited States'
            globe.annotate(label,(x,y),xytext=(7,-10 if row.City=='Fort Worth' else 7),textcoords='offset points',fontsize=9.7,color=color,va='top' if row.City=='Fort Worth' else 'bottom')
    x,y=trans.transform(108,32)
    globe.annotate('China',(x,y),xytext=(16,12),textcoords='offset points',fontsize=9.7,color='#344752',ha='left',arrowprops={'arrowstyle':'-','lw':.6,'color':'#819097'})
    gpd.GeoSeries([local_land],crs=4326).plot(ax=detail,color='#F1F4F5',edgecolor='none',zorder=0)
    gpd.GeoSeries([inside_lines],crs=4326).plot(ax=detail,color='#9BAFB8',linewidth=.45,zorder=1)
    offsets=dict(s3.LOCATOR_OFFSETS);offsets.update({'Chengdu':(4,12),'Hangzhou':(-5,-17)})
    for row in points.itertuples(index=False):
        role='Original external' if row.Role=='External validation' else 'Development'
        color,marker=ROLES[role]
        detail.scatter(row.Longitude,row.Latitude,s=37,marker=marker,facecolor='white',edgecolor=color,lw=1.05,zorder=4)
        ox,oy=offsets[row.City]
        ha='right' if row.City=='Hangzhou' else ('center' if ox<0 else 'left')
        detail.annotate("Xi'an" if row.City=='Xian' else row.City,(row.Longitude,row.Latitude),xytext=(ox,oy),textcoords='offset points',fontsize=9.7,color=color,ha=ha,va='center',zorder=5,bbox={'facecolor':'white','edgecolor':'none','alpha':.9,'pad':.15})
    xmin,xmax,ymin,ymax=s3.LOCATOR_VIEW
    detail.set(xlim=(xmin,xmax),ylim=(ymin,ymax),aspect=1/np.cos(np.deg2rad(31.5)))
    detail.set_anchor('W');detail.set_xticks([]);detail.set_yticks([])
    for spine in detail.spines.values():spine.set_color('#A7B4BA');spine.set_linewidth(.5)
    detail.set_title('China: seven original cities',fontsize=10,loc='left',pad=4)
    legend=fig.add_axes((.025,.735,.95,.028));legend.axis('off')
    handles=[Line2D([],[],marker=m,mfc='white',mec=c,ls='none',ms=5.8,label=f'{role} ({n})') for (role,(c,m)),n in zip(ROLES.items(),[5,2,2])]
    legend.legend(handles=handles,loc='center',ncol=3,frameon=False,fontsize=9.7,handletextpad=.35,columnspacing=1)
    stroke=[pe.Stroke(linewidth=.82,foreground='white'),pe.Stroke(linewidth=.58,foreground='#603A18'),pe.Normal()]
    positions={};pixels={};panels=[(.09,.400,'Shenzhen',2020,'(b)'),(.565,.400,'Shenzhen',2024,'(c)'),(.09,.064,'Kunming',2020,'(d)'),(.565,.064,'Kunming',2024,'(e)')]
    for left,bottom,city,year,panel in panels:
        ax=fig.add_axes((left,bottom,.389,.297))
        s3.draw_rgb(ax,arrays[(city,year)],title=f'{panel} {city} | {year} Q4',show_x=city=='Kunming',show_y=year==2020,north=year==2020)
        for t in ax.texts:t.set_fontsize(8.5)
        exp=samples[city].loc[samples[city]['class'].eq(2)]
        xy=exp[['x_km','y_km']].to_numpy()
        scatter=ax.scatter(xy[:,0],xy[:,1],s=5.6,marker='^',facecolors='none',edgecolors='#EF8C23',linewidths=.42,alpha=.90,zorder=12,rasterized=False,path_effects=stroke)
        assert np.array_equal(scatter.get_offsets().data,xy)
        positions[f'{city}_{year}']={'count':len(exp),'coordinate_bytes_sha256':hashlib.sha256(xy.tobytes()).hexdigest(),'sample_id_sha256':hashlib.sha256('\n'.join(exp.sample_id.astype(str)).encode()).hexdigest()}
        pixels[f'{city}_{year}']=hashlib.sha256(s3.rgb_display(arrays[(city,year)]).tobytes()).hexdigest()
    for city,n in [('Shenzhen',296),('Kunming',71)]:
        assert positions[f'{city}_2020']==positions[f'{city}_2024']
        assert positions[f'{city}_2020']['count']==n
    foot=fig.add_axes((.04,.005,.94,.025));foot.axis('off')
    foot.legend(handles=[Line2D([],[],marker='^',ls='none',mfc='none',mec='#EF8C23',mew=.42,ms=5.5,path_effects=stroke,label='2020-2024 Strict Expansion sample locations (shown in both years)')],loc='center',frameon=False,fontsize=9)
    fig.canvas.draw();gap=detail.get_position().x0-globe.get_position().x1
    gap_mm=gap*137.0584
    assert 0<=gap_mm<=5,(gap,gap_mm)
    sample_qa.to_csv(OUT/'Figure2_frozen_window_sample_check_v2.csv',index=False)
    raster_qa.to_csv(OUT/'Figure2_frozen_raster_check_v2.csv',index=False)
    a=save(fig,'Figure2')
    return {**a,'gap_at_manuscript_width_mm':gap_mm,'locator_font_native_pt':9.7,'locator_font_final_pt':9.7*5.396/7.48,'expansion_positions':positions,'display_pixel_bytes_sha256':pixels,'imagery_and_samples_unchanged':True,'world_national_borders_drawn':False,'regional_national_outline_drawn':False,'regional_lines':'shared internal provincial context only; exterior removed','map_review_number':'NOT_VERIFIED_NOT_CLAIMED','data_permission':'Natural Earth public domain; official map approval is separate','world_cartographic_simplification_m':5000,'derived_context_geometry_repairs':geometry_repairs}

def configure_data(root):
    global gpd,Transformer,box,s3
    import geopandas as gpd
    from pyproj import Transformer
    from shapely.geometry import box
    import stage20d_s3_real_imagery_figure2 as s3
    root=Path(root).resolve()
    s3.ROOT=root
    s3.INPUT=root/'outputs/figures/STAGE20D_S2_REAL_IMAGERY/input'
    s3.META=s3.INPUT/'S2SR_RGB_Stage20D_S2_metadata.csv'
    s3.WINDOWS_CSV=root/'outputs/manuscript/figure2_spatial_window_selection.csv'
    s3.LOCATOR_POINTS=root/'outputs/paper/source_data/Figure2_study_area_v2_source.csv'
    s3.NATURAL_EARTH=root/'data/reference/ne_10m_admin_1_states_provinces_v5.1.1.zip'
    s3.SAMPLE_FILES={c:root/f'data/processed/{c}_AEF_195D.parquet' for c in ['Shenzhen','Kunming']}
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--figure',choices=['1','2'],required=True)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--data-root',type=Path,help='Authorized original-layout inputs; required for Figure 2')
    args=parser.parse_args();OUT=args.output_dir.resolve();OUT.mkdir(parents=True,exist_ok=True)
    if args.figure=='1':audit=framework()
    else:
        if not args.data_root:parser.error('Figure 2 requires separately acquired authorized inputs via --data-root')
        configure_data(args.data_root);audit=geographic()
    (OUT/'figure_checks.json').write_text(json.dumps({'checks':audit,'input_sha256':inputs},indent=2),encoding='utf-8')
