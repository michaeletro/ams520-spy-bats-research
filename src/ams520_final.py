"""Reproduce latest-paper comparisons from analytical aggregates, not raw market data."""
from pathlib import Path
import csv, hashlib, json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def load_final_tables(folder):
    folder=Path(folder);meta=json.loads((folder/'manifest.json').read_text());tables={}
    forbidden={'program_id','session_id','account_id','capture_id','order_id','midpoint','ask_ladder_json','received_unix_us'}
    for name,item in meta['tables'].items():
        p=folder/item['file']
        if p.stat().st_size!=item['bytes'] or hashlib.sha256(p.read_bytes()).hexdigest()!=item['sha256']:raise ValueError('Final aggregate checksum mismatch: '+name)
        with p.open(newline='') as f:header=next(csv.reader(f))
        if forbidden.intersection(header):raise ValueError('Individual market or account columns are forbidden')
        d=pd.read_csv(p)
        if len(d)!=item['rows']:raise ValueError('Final aggregate row count changed')
        tables[name]=d
    return tables,meta

def cap_rankings(tables):
    d=tables['child_cap'];d=d[d.track.eq('discrete_snapshot') & d.operational_mode.eq('segment_resume_same_run_epoch')];rows=[]
    for (cap,deadline),g in d.groupby(['cap','deadline_seconds']):
        if len(g)!=9 or g.policy.nunique()!=9 or not g.starts.eq(53).all() or not g.all_deadline_marked_starts.eq(39).all():raise ValueError('Child-cap shared cohort changed')
        f=g[g.policy.eq('fastest_feasible')].iloc[0]
        rows.append(dict(cap=cap,deadline_min=deadline/60,fastest_completed=f.completed,fastest_cvar95_bp=f.all_deadline_cvar95_bp,fastest_led_completion=bool(f.completed==g.completed.max()),fastest_led_cvar=bool(f.all_deadline_cvar95_bp<=g.all_deadline_cvar95_bp.min()+1e-10)))
    return pd.DataFrame(rows)

def holdout_contrasts(tables):
    d=tables['holdout'].set_index('sample').loc[['all','triggered']].copy()
    for p in ['fastest','challenger']:
        if (d[p+'_completed']>d.starts).any() or (d.verified_marks>d.starts).any():raise ValueError('Holdout support counts invalid')
    for metric in ['completed','mean_marked_shortfall_bp','cvar95_bp']:
        if not np.allclose(d['challenger_'+metric]-d['fastest_'+metric],d['paired_delta_'+metric],atol=1e-10,rtol=0):raise ValueError('Paired contrast mismatch')
    return d[['starts','arrival_dates','verified_marks','fastest_completed','challenger_completed','fastest_mean_marked_shortfall_bp','challenger_mean_marked_shortfall_bp','paired_delta_mean_marked_shortfall_bp','fastest_cvar95_bp','challenger_cvar95_bp','paired_delta_cvar95_bp']]

def validate_final(tables):
    c=cap_rankings(tables);h=holdout_contrasts(tables);r=tables['regime_best'];e=tables['example']
    if not np.allclose(e[['timing_bp','spread_bp','walking_bp']].sum(axis=1),e.total_shortfall_bp,atol=1e-10):raise ValueError('Example components mismatch')
    return {'12 primary child-cap settings preserve fastest completion and tail lead':bool(len(c)==12 and c.fastest_led_completion.all() and c.fastest_led_cvar.all()),'Retrospective regime ranking has 36 cells and 35 completion losses':bool(len(r)==36 and r.completion_delta.lt(0).sum()==35 and r.completion_delta.eq(0).sum()==1),'Fresh-date completion is 29/39 for both and risk uses 38 marks':bool(h.loc['all','starts']==39 and h.loc['all','verified_marks']==38 and h.loc['all','fastest_completed']==h.loc['all','challenger_completed']==29),'Fresh-date sample mean improves but overall CVaR ties':bool(h.loc['all','paired_delta_mean_marked_shortfall_bp']<0 and abs(h.loc['all','paired_delta_cvar95_bp'])<1e-10),'Activated tail worsens on eight starts and one date':bool(h.loc['triggered','starts']==8 and h.loc['triggered','arrival_dates']==1 and h.loc['triggered','paired_delta_cvar95_bp']>4.6687),'Same-start normalized components reconcile':True}

def plot_cap_summary(tables):
    d=tables['child_cap'];d=d[d.track.eq('discrete_snapshot') & d.operational_mode.eq('segment_resume_same_run_epoch') & d.deadline_seconds.eq(1800)]
    fig,ax=plt.subplots(1,2,figsize=(10.5,3.5),layout='constrained')
    for p,label in [('fastest_feasible','Fastest'),('flex_no_slopes','Monotone base'),('flex_slopes','Monotone + levels'),('flex_slope_changes','Monotone + changes')]:
        g=d[d.policy.eq(p)].sort_values('cap');ax[0].plot(g.cap,g.completed,'o-',label=label);ax[1].plot(g.cap,g.all_deadline_cvar95_bp,'o-',label=label)
    ax[0].set(xlabel='Absolute child cap (units)',ylabel='Completed / 53 starts',xticks=[25,50,100]);ax[1].set(xlabel='Absolute child cap (units)',ylabel='CVaR95 on same 39 marks (bp)',xticks=[25,50,100]);ax[1].legend(frameon=False,fontsize=8);fig.suptitle('Earlier development replay: 30-minute deadline');return fig

def plot_holdout_summary(tables):
    d=holdout_contrasts(tables);fig,ax=plt.subplots(1,3,figsize=(11.8,3.6),layout='constrained');x=np.arange(2)
    for shift,p,label in [(-.18,'fastest','Fastest'),(.18,'challenger','Steep rule')]:
        ax[0].bar(x+shift,d[p+'_completed']/d.starts,width=.34,label=label);ax[1].bar(x+shift,d[p+'_mean_marked_shortfall_bp'],width=.34);ax[2].bar(x+shift,d[p+'_cvar95_bp'],width=.34)
    for a in ax:a.set_xticks(x,['All starts','Activated'],rotation=10);a.axhline(0,color='#607080',lw=.6)
    ax[0].set(ylabel='Completion fraction',ylim=(0,1));ax[0].legend(frameon=False);ax[1].set_ylabel('Mean marked loss (bp)');ax[2].set_ylabel('CVaR95 (bp)');fig.suptitle('Nov18 holdout: 39/8 arrivals and 38/8 marks; one date');return fig

def plot_example_components(tables):
    e=tables['example'].set_index('policy');policies=['fastest_feasible','steep_monotone_then_fastest'];labels=['Fastest','Steep rule'];fig,ax=plt.subplots(1,2,figsize=(10.5,3.5),layout='constrained');left=np.zeros(2)
    for key,label in [('timing_bp','Timing'),('spread_bp','Half-spread'),('walking_bp','Walking')]:
        ax[0].barh(labels,e.loc[policies,key],left=left,label=label);left+=e.loc[policies,key].to_numpy()
    ax[0].set_xlabel('Same-start shortfall (bp)');ax[0].legend(frameon=False);ax[1].bar(labels,e.loc[policies,'completion_seconds']/60);ax[1].set_ylabel('Minutes to complete 200 units');fig.suptitle('Documented worst activated challenger example: analytical components');return fig
