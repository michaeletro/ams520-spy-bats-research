"""Verify and plot the saved forecast and dynamic-pressure comparisons."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

LEARNED = tuple(f'{family}_{variant}' for family in ('power', 'flex')
                for variant in ('no_slopes', 'slopes', 'slope_changes'))
PERSISTENCE = 'current_book_persistence'
FASTEST = 'fastest_feasible'
HORIZONS = [1, 2, 5, 10]
PRESSURE_GRID = [0., .05, .10, .12, .15, .20, .30, .50, 1.]


def validate_extensions(tables):
    forecast = tables['forward_cost']
    if len(forecast) != 112 or forecast.duplicated(['size','target','horizon_seconds','policy']).any():
        raise ValueError('Forward-cost evaluation cells must be unique and complete')
    for (size, target), block in forecast.groupby(['size','target']):
        assert sorted(block.horizon_seconds.unique()) == HORIZONS
        assert set(block.policy) == {PERSISTENCE, *LEARNED} and len(block) == 28
        assert block.n.eq({'max_original':82039,'100_stress':46937}[size]).all() and block.dates.eq(8).all()
        raw = block.set_index(['horizon_seconds','policy'])
        for metric in ('mae','mse'):
            by_h = raw[metric].unstack('policy')
            delta = by_h.sub(by_h[PERSISTENCE], axis=0).stack().reindex(raw.index)
            assert np.allclose(delta,raw[f'delta_{metric}_vs_persistence'],rtol=0,atol=1e-12)
    alt = forecast[forecast.policy.isin(LEARNED)]
    cap = forecast[(forecast['size']=='max_original') & (forecast.target=='walking')]
    stress = alt[(alt['size']=='100_stress') & (alt.target=='walking')]
    observed_wins = set(zip(stress[stress.delta_mae_vs_persistence.lt(0)].horizon_seconds,
                            stress[stress.delta_mae_vs_persistence.lt(0)].policy))
    expected_wins = {(5,policy) for policy in LEARNED if policy.startswith('flex_')} | {(10,'flex_no_slopes')}

    pressure = tables['dynamic_pressure']
    assert len(pressure)==72 and not pressure.duplicated(['coefficient','policy']).any()
    assert pressure.source_starts.eq(53).all() and pressure.marked_starts.eq(39).all()
    assert pressure.admitted_dates.eq(8).all() and pressure.marked_dates.eq(6).all()
    assert pressure.deadline_seconds.eq(1800).all() and pressure.half_life_seconds.eq(30).all()
    assert sorted(pressure.coefficient.unique()) == PRESSURE_GRID
    costs = pressure.pivot(index='coefficient',columns='policy',values='cvar95_bp')
    assert set(costs.columns)=={FASTEST,'twap',*LEARNED} and not costs.isna().any().any()
    counts = pressure.pivot(index='coefficient',columns='policy',values='completed_count')
    delta = costs.drop(columns=FASTEST).sub(costs[FASTEST],axis=0)
    completion_delta = counts.drop(columns=FASTEST).sub(counts[FASTEST],axis=0)
    impact = pressure.set_index(['coefficient','policy'])
    check = costs.sub(costs[FASTEST],axis=0).stack().reindex(impact.index)
    assert np.allclose(check,impact.cvar95_delta_vs_fastest_bp,rtol=0,atol=1e-12)
    selected = ['fastest_feasible','twap','power_slope_changes']
    return {
        'Forward walking is zero for persistence at the original cap': cap[cap.policy.eq(PERSISTENCE)].mae.eq(0).all(),
        'All six lower 100-unit walking MSE across four horizons': len(stress)==24 and stress.delta_mse_vs_persistence.lt(0).all(),
        'Walking MAE improves only for selected monotone forecasts': observed_wins==expected_wins,
        'Including future half-spread favors persistence on MAE': alt[alt.target.eq('liquidity_ex_timing')].delta_mae_vs_persistence.gt(0).all(),
        'All seven dynamic alternatives first lower CVaR at tested .12': delta.loc[:.10].gt(0).all().all() and delta.loc[.12].lt(0).all(),
        'Dynamic scenario preserves measured trade-off at .12': counts.loc[.12,selected].tolist()==[47,6,9] and np.allclose(costs.loc[.12,selected],[11.705969705461854,11.677709127916923,11.281379297754878],atol=1e-10,rtol=0),
        'No dynamic alternative matches fastest on completion': completion_delta.lt(0).all().all(),
    }


def plot_dynamic_pressure(table):
    fig, axes = plt.subplots(1,2,figsize=(10.5,3.6),layout='constrained')
    policies = [(FASTEST,'Fastest feasible','#17354C','-'), ('twap','Time paced','#A04D20','--'),
                ('power_slope_changes','Power + levels and changes','#007A78','-')]
    for policy,label,color,line in policies:
        rows = table[table.policy.eq(policy) & table.coefficient.le(.20)].sort_values('coefficient')
        axes[0].plot(rows.coefficient,rows.cvar95_delta_vs_fastest_bp,'o',linestyle=line,color=color,label=label)
        axes[1].plot(rows.coefficient,rows.completed_count,'o',linestyle=line,color=color)
    for ax in axes:
        ax.axvspan(.10,.12,color='#D9EEEA')
        ax.set_xlabel('Assumed pressure (bp per 1% of top-three ask depth)')
    axes[0].axhline(0,color='#526678',lw=.8)
    axes[0].set_ylabel('CVaR minus fastest (bp), 39 marks')
    axes[1].set(ylabel='Completed buys out of 53',ylim=(0,53))
    axes[0].legend(frameon=False,fontsize=8)
    fig.suptitle('$1M dynamic replay, 30-minute deadline, 30-second half-life')
    return fig
