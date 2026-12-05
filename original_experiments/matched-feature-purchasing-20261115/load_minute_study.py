"""Read-only portable access to the sealed minute-deadline purchasing study.

No model fitting, brokerage calls, database access or pickle deserialization.
"""
from pathlib import Path,PurePosixPath
import hashlib,itertools,json,re
import numpy as np
import pandas as pd
PROTOCOL_SHA='06ac853c8674e4a7bbb6f372530381ac7d7f6da3c8da68960e9e68daa3cc1c4b'
MODEL_PROTOCOL_SHA='a18a62027279836aa93b8e64eb54e371ee386bebab16bcff2812b2d90318c47d'
POLICIES=('fastest_feasible','twap','current_book_persistence','power_no_slopes','power_slopes',
          'power_slope_changes','flex_no_slopes','flex_slopes','flex_slope_changes')
FIGURES=('01_minute_completion_against_fastest','02_minute_residual_inventory',
 '03_pairwise_completed_costs','04_all4_pairwise_cost_effects',
 '05_all9_and_marked_sensitivity','06_joint_fastest_test_effects',
 '07_pairwise_CVaR_and_support','08_target_size_completion_effects',
 '09_waiting_and_marked_loss','10_mode_boundaries_and_model_use')

def sha256(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()

def _expected(entry):
    value=entry.get('manifest_sha256',entry.get('manifestsha',entry.get('manifest_sha')))
    if not isinstance(value,str) or not re.fullmatch('[a-f0-9]{64}',value):raise ValueError('Pin the saved manifest SHA-256')
    return value

class SealedFolder:
    def __init__(self,folder,expected=None,verify_all=True):
        self.folder=Path(folder).resolve();self.manifest_path=self.folder/'manifest.json'
        self.manifest_sha256=sha256(self.manifest_path)
        if expected is not None and self.manifest_sha256!=expected:raise ValueError('Saved manifest identity changed')
        self.manifest=json.loads(self.manifest_path.read_text())
        status=str(self.manifest.get('status',''))
        if not status.startswith('complete') or any(word in status for word in ('failed','partial','interrupted','pending','running')):
            raise ValueError('Only completed sealed artifacts can be loaded')
        if verify_all:self.verify_all()
    def path(self,relative):
        if not isinstance(relative,str):raise ValueError('Artifact must use relative path text')
        parts=PurePosixPath(relative)
        if not isinstance(relative,str) or ':' in relative or '\\' in relative or parts.is_absolute() or '..' in parts.parts:
            raise ValueError('Artifact must remain within its sealed package')
        path=self.folder.joinpath(*parts.parts)
        if path.is_symlink() or not path.resolve().is_relative_to(self.folder):raise ValueError('Artifact path escapes its package')
        return path
    def artifact(self,relative):
        if relative not in self.manifest['artifacts']:raise ValueError('Artifact is not covered by the saved manifest')
        path=self.path(relative);wanted=self.manifest['artifacts'][relative]
        if not path.is_file() or path.stat().st_size!=wanted['bytes'] or sha256(path)!=wanted['sha256']:
            raise ValueError('Artifact integrity check failed: '+relative)
        return path
    def verify_all(self):
        for relative in self.manifest['artifacts']:self.artifact(relative)
        return True
    def json(self,relative):return json.loads(self.artifact(relative).read_text())
    def matching(self,stem):
        return sorted(p for p in self.manifest['artifacts'] if PurePosixPath(p).name in (stem+'.csv',stem+'.csv.gz'))
    def csv(self,relative,columns=None):
        path=self.artifact(relative)
        header=pd.read_csv(path,nrows=0).columns
        names=list(header) if columns is None else list(columns)
        text={name:'string' for name in names if name.endswith(('_id','_ns','_us','_exact')) or name in
              ('day','track','policy','model','reference_policy','partition','role','session_id')}
        return pd.read_csv(path,usecols=columns,dtype=text,float_precision='round_trip')
    def table(self,stem,columns=None):
        files=self.matching(stem)
        if not files:raise KeyError('No sealed table named '+stem)
        parts=[self.csv(name,columns) for name in files]
        return parts[0] if len(parts)==1 else pd.concat(parts,ignore_index=True,sort=False)

class MinuteStudy:
    def __init__(self,root,verify_all=True):
        index_path=Path(root)
        if index_path.is_dir():index_path=index_path/'study_index.json'
        if type(verify_all) is not bool:raise ValueError('verify_all must be an explicit boolean')
        self.verify_all=verify_all
        self.index_path=Path(index_path).resolve();self.root=self.index_path.parent
        self.index_sha256=sha256(self.index_path);self.index=json.loads(self.index_path.read_text())
        sidecar=self.root/'study_index.sha256'
        if sidecar.exists() and sidecar.read_text().strip().split()[0]!=self.index_sha256:raise ValueError('Saved study index SHA-256 differs from its sidecar')
        self.entries={};self.fits={}
        protocol=self.index['protocol'];file=self._relative(protocol['path'])
        expected=protocol.get('sha256',protocol.get('manifest_sha256'))
        if expected!=PROTOCOL_SHA or sha256(file)!=PROTOCOL_SHA:raise ValueError('Frozen minute-deadline protocol identity changed')
        self.protocol=json.loads(file.read_text())
        parent=self.index.get('model_parent_protocol',self.index.get('model_parent_protocol_sha256'))
        if isinstance(parent,dict):
            parent_hash=parent.get('sha256',parent.get('manifest_sha256'))
            if parent.get('path') and sha256(self._relative(parent['path']))!=parent_hash:raise ValueError('Saved parent model protocol bytes changed')
        else:parent_hash=parent
        if parent_hash!=MODEL_PROTOCOL_SHA:raise ValueError('Pin the unchanged original ten-second model protocol separately')
        self.model_parent_protocol_sha256=parent_hash
        self.numerical_addendum=None;addendum=self.index.get('numerical_addendum')
        if addendum:
            path=self._relative(addendum['path']);wanted=addendum.get('sha256',addendum.get('manifest_sha256'))
            if sha256(path)!=wanted:raise ValueError('Pinned finite-bookkeeping addendum changed')
            self.numerical_addendum=path.read_text()
        self.validation_contract_addendum=None
        contract=self.index.get('validation_contract_addendum')
        if contract:
            path=self._relative(contract['path']);wanted=contract.get('sha256',contract.get('manifest_sha256'))
            if sha256(path)!=wanted:raise ValueError('Pinned validation-contract addendum changed')
            self.validation_contract_addendum=path.read_text()
        for entry in self.index['entries']:
            quantity=int(entry['quantity'])
            if quantity in self.entries:raise ValueError('Repeated inference quantity')
            folder=SealedFolder(self._relative(entry['path']),_expected(entry),verify_all=verify_all)
            if folder.manifest.get('protocol_sha256',folder.manifest.get('frozen_protocol_sha256'))!=PROTOCOL_SHA:raise ValueError('Inference protocol identity changed')
            self.entries[quantity]=folder
        for entry in self.index['fit_entries']:
            quantity=int(entry['quantity'])
            if quantity in self.fits:raise ValueError('Repeated fitted-model quantity')
            folder=SealedFolder(self._relative(entry['path']),_expected(entry),verify_all=verify_all)
            if folder.manifest.get('frozen_protocol_sha256')!=MODEL_PROTOCOL_SHA:raise ValueError('The reused fitted models must retain their original protocol')
            self.fits[quantity]=folder
        self.source=None;entry=self.index.get('input_source')
        if isinstance(entry,list):entry=next((e for e in entry if 'matric' in e.get('name','')),entry[0] if entry else None)
        if entry:self.source=SealedFolder(self._relative(entry['path']),_expected(entry),verify_all=verify_all)
        if self.source is not None:
            wanted=self.protocol.get('source',{}).get('export_manifest_sha256')
            if wanted and self.source.manifest_sha256!=wanted:raise ValueError('Daily source export differs from the frozen protocol')
        self.source_cohort=None;self.cohort_anchors=None
        entry=self.index.get('source_cohort_entry')
        if entry:
            self.source_cohort=SealedFolder(self._relative(entry['path']),_expected(entry),verify_all=verify_all)
            anchor_path=self.source_cohort.artifact('anchor_metadata.json')
            wanted=self.protocol.get('cohort',{}).get('source_only_anchor_metadata_sha256')
            if wanted and sha256(anchor_path)!=wanted:raise ValueError('Canonical anchor identities differ from the frozen protocol')
            self.cohort_anchors=pd.DataFrame(json.loads(anchor_path.read_text()))
            if self.cohort_anchors.program_id.duplicated().any():raise ValueError('Canonical anchor IDs must be unique')
            parameters=self.source_cohort.json('parameters.json')
            wanted_route=self.protocol.get('cohort',{}).get('capture_route_id')
            if wanted_route and parameters.get('capture_route_id')!=wanted_route:raise ValueError('Canonical capture route identity changed')
        self.figures=None
    def _relative(self,relative):
        if not isinstance(relative,str):raise ValueError('Index paths must use portable relative text')
        parts=PurePosixPath(relative)
        if parts.is_absolute() or '..' in parts.parts or ':' in relative or '\\' in relative:raise ValueError('Index paths must be portable and relative')
        path=self.root.joinpath(*parts.parts)
        if not path.resolve().is_relative_to(self.root):raise ValueError('Indexed path escapes the portable folder')
        return path
    def table(self,name,*,quantity=200,operational_mode=None,track=None,deadline=None,risk=0.,fee=0.,columns=None):
        # Filter using the complete table first, so projection cannot remove
        # a scenario field and accidentally mix operational modes/deadlines.
        result=self.entries[int(quantity)].table(name)
        if len(result) and 'target_quantity' in result and not np.isclose(result.target_quantity,float(quantity)).all():raise ValueError('Table target differs from sealed index')
        result=self.primary(result,quantity=quantity,operational_mode=operational_mode,track=track,deadline=deadline,risk=risk,fee=fee)
        return result.loc[:,list(columns)].copy() if columns is not None else result.copy()
    def primary(self,table,*,quantity=200,operational_mode=None,track=None,deadline=None,risk=0.,fee=0.):
        result=table.copy()
        for field,value in [('target_quantity',quantity),('deadline_seconds',deadline),('risk_bps',risk),('fee_per_child',fee)]:
            if field in result and value is not None:result=result[np.isclose(result[field],value)]
        for field,value in [('operational_mode',operational_mode),('track',track)]:
            if field in result and value not in (None,'both'):result=result[result[field].eq(value)]
        return result.copy()
    def source_coverage(self):
        return self.source.table('coverage') if self.source is not None else pd.DataFrame()
    def source_anchors(self):
        return self.cohort_anchors.copy() if self.cohort_anchors is not None else pd.DataFrame()
    def source_route(self):
        return pd.DataFrame(self.source_cohort.json('capture_route.json')) if self.source_cohort is not None else pd.DataFrame()
    def verify_figures(self):
        self.figures=SealedFolder(self.root/'figures')
        manifest=self.figures.manifest
        if manifest.get('study_index_sha256')!=self.index_sha256 or manifest.get('protocol_sha256')!=PROTOCOL_SHA:
            raise ValueError('Figures do not belong to this sealed study index/protocol')
        if manifest.get('figures')!=10:raise ValueError('Expected all ten saved research figures')
        for stem in FIGURES:
            self.figures.artifact(stem+'.png');self.figures.artifact(stem+'_data.csv')
        return True
    def figure_path(self,name):
        if not isinstance(name,str) or not re.fullmatch('[A-Za-z0-9_-]+',name):raise KeyError('Use a saved figure stem')
        if self.figures is None:self.verify_figures()
        return self.figures.artifact(name+'.png')
    def figure(self,name):return self.figure_path(name)
    def figure_data(self,name):
        if self.figures is None:self.verify_figures()
        return self.figures.csv(name+'_data.csv')
    def model_cards(self,quantity=200):
        folder=self.fits[int(quantity)];rows=[]
        files=sorted(p for p in folder.manifest['artifacts'] if p.startswith('releases/') and p.endswith('.metadata.json'))
        for file in files:
            meta=folder.json(file)
            for family,setting in meta['selected_settings'].items():
                boost=setting['boosting']
                rows.append(dict(track=meta['track'],day=meta['release_day'],family=family,
                    power_exponent=setting['exponent'],common_three_arm_validation_MSE_bps2=setting['mean_three_arm_validation_mse_bps2'],max_iter=boost[0],max_leaf_nodes=boost[1],L2_regularization=boost[2],
                    train_origins=len(meta['train_origin_ids']),validation_origins=len(meta['validation_origin_ids']),
                    selected_calibration_origins=len(meta['selected_origin_ids']),fit_seconds=meta['fit_elapsed_seconds'],
                    label_cutoff_us=meta['availability_label_us'],virtual_fit_finished_us=meta['virtual_fit_finished_us'],
                    candidate_history_ready=meta['fit_finished_before_candidate_history']))
        return pd.DataFrame(rows)
    def feature_manifest(self,quantity=200):
        folder=self.fits[int(quantity)]
        file=next(p for p in sorted(folder.manifest['artifacts']) if p.startswith('releases/') and p.endswith('.metadata.json'))
        return folder.json(file)['feature_manifest']
    def scaler_table(self,quantity=200,track='discrete_snapshot',day=None,arm='slope_changes'):
        folder=self.fits[int(quantity)]
        files=sorted(p for p in folder.manifest['artifacts'] if p.startswith('releases/'+track+'-') and p.endswith('.scalers.json'))
        file=next((p for p in files if day is None or day in PurePosixPath(p).name),None)
        if file is None:raise KeyError('No saved scaler for this track/date')
        model=folder.json(file)[arm]
        return pd.DataFrame(dict(feature=model['feature_names']+['known_horizon_fraction'],mean=model['scaler_mean'],
            standard_deviation=model['scaler_span'],TRAIN_min=model['training_feature_min'],TRAIN_max=model['training_feature_max']))
    def first_model_curve(self,quantity=200,track='discrete_snapshot',horizon=10):
        folder=self.fits[int(quantity)]
        files=sorted(p for p in folder.manifest['artifacts'] if p.startswith('releases/'+track+'-') and p.endswith('.forecast_predictions.csv.gz'))
        if not files:raise KeyError('No scored model curves available')
        data=folder.csv(files[0]);data=data[data.horizon_seconds.eq(horizon)].copy()
        first=int(data.origin_us.map(int).min());data=data[data.origin_us.map(int).eq(first)]
        return data.sort_values('size_fraction',kind='stable'),files[0]
    def model_parameters(self):
        entry=self.index.get('model_parameters_entry')
        if not entry:raise KeyError('The optional saved tree-parameter export is not indexed')
        folder=SealedFolder(self._relative(entry['path']),_expected(entry),verify_all=self.verify_all)
        if folder.manifest.get('protocol_sha256')!=MODEL_PROTOCOL_SHA:raise ValueError('Saved tree parameters must retain the original parent protocol')
        return folder

def empirical_tail(loss,day,alpha):
    """Independent date-equal empirical mean, VaR and fractional-tail CVaR."""
    x=np.asarray(loss,dtype=float);d=np.asarray(day,dtype=str)
    keep=np.isfinite(x);x=x[keep];d=d[keep]
    if not len(x):return dict(empirical_mean=np.nan,var=np.nan,cvar=np.nan,source_dates=0)
    dates,counts=np.unique(d,return_counts=True);count=dict(zip(dates,counts))
    weights=np.asarray([1/(len(dates)*count[v]) for v in d]);weights/=weights.sum()
    order=np.argsort(x,kind='stable');xx=x[order];ww=weights[order]
    var=xx[min(np.searchsorted(np.cumsum(ww)+1e-14,alpha,side='left'),len(xx)-1)]
    allocated=weights*(x>var);remaining=max(0.,1-alpha-allocated.sum());tied=x==var
    if tied.any():allocated[tied]=weights[tied]*(remaining/weights[tied].sum())
    return dict(empirical_mean=float(np.dot(weights,x)),var=float(var),cvar=float(np.dot(allocated,x)/(1-alpha)),source_dates=len(dates))

def exact_date_signflip(daily_means):
    x=np.asarray(daily_means,dtype=float);x=x[np.isfinite(x)]
    if not len(x):return np.nan,np.nan
    observed=float(x.mean());contributions=x/len(x)
    tolerance=1e-12*max(1.,abs(observed),np.abs(contributions).sum());threshold=abs(observed)-tolerance
    if threshold<=0:return observed,1.
    stats=np.asarray([np.dot(signs,contributions) for signs in itertools.product((-1.,1.),repeat=len(x))])
    return observed,float(np.mean(np.abs(stats)>=threshold))

def holm14(values):
    p=np.asarray(values,dtype=float);result=np.full(len(p),np.nan);finite=np.flatnonzero(np.isfinite(p));last=0.
    if len(p)!=14:raise ValueError('This protocol declares a 14-contrast family')
    for rank,i in enumerate(sorted(finite,key=lambda j:(p[j],j))):
        last=max(last,(14-rank)*p[i]);result[i]=min(1.,last)
    return result


def holm_family(values,family_size):
    p=np.asarray(values,dtype=float)
    if len(p)!=family_size:raise ValueError('Keep every predeclared contrast in its multiplicity family')
    result=np.full(len(p),np.nan);finite=np.flatnonzero(np.isfinite(p));last=0.
    for rank,i in enumerate(sorted(finite,key=lambda j:(p[j],j))):
        last=max(last,(family_size-rank)*p[i]);result[i]=min(1.,last)
    return result


def verify_exact_identities(frame):
    """Every minute quantity/exposure identity is exact, with no epsilon."""
    from fractions import Fraction
    fields=('target_quantity_exact','executed_quantity_exact','remaining_quantity_exact','unfilled_quantity_seconds_exact','held_quantity_seconds_exact','unfilled_squared_quantity_seconds_exact')
    required=set(fields)|{'deadline_seconds','completed','arithmetic_policy','operational_mode','start_ns','deadline_ns','start_us','deadline_us',
        'forecast_seconds','history_seconds','planner_contract','expected_price_change_bps','learned_price_models'}
    if not required.issubset(frame):raise ValueError('Read original exact financial strings and arithmetic policy')
    for name in ('expected_price_change_bps','learned_price_models'):
        if not pd.to_numeric(frame[name],errors='coerce').eq(0).all():raise ValueError('Keep all directional forecasts fixed at zero')
    for row in frame.to_dict('records'):
        exact=[row[name] for name in fields]
        if not all(isinstance(v,str) for v in exact):raise ValueError('Do not parse exact financial values through float')
        try:Q,X,R,A,H,S=map(Fraction,exact)
        except (ValueError,ZeroDivisionError):raise ValueError('Finite exact financial strings required') from None
        T=int(row['deadline_seconds']);done=row['completed'];policy=row['arithmetic_policy']
        if T not in (300,600,900,1800) or policy!='finite_child384_division_guard1024':raise ValueError('Require frozen minute-deadline finite-child arithmetic')
        if not isinstance(done,(bool,np.bool_)):raise ValueError('Completion flags must be explicit booleans')
        if Q<=0 or min(X,R,A,H,S)<0 or S>Q*Q*T or Q!=X+R or A+H!=Q*T or bool(done)!=(R==0):raise ValueError('Exact quantity/exposure/residual identity failed')
        if row['operational_mode'] not in ('strict_stop','segment_resume_same_run_epoch'):raise ValueError('Keep the two declared operational modes separate')
        if row['forecast_seconds']!=10 or row['history_seconds']!=10 or row['planner_contract']!='absolute_clock_milestone_bounded_MPC':raise ValueError('Keep the original ten-second forecast and bounded planner')
        clocks=[]
        for field in ('start_ns','deadline_ns','start_us','deadline_us'):
            value=row[field]
            if not isinstance(value,str) or not re.fullmatch('0|[1-9][0-9]{0,21}',value):raise ValueError('Original clocks must remain exact integer strings')
            clocks.append(int(value))
        if clocks[1]-clocks[0]!=T*10**9 or clocks[3]-clocks[2]!=T*10**6:raise ValueError('Minute deadlines must not rescale or rebase original clocks')
    return dict(rows=len(frame),all_minute_quantities_exact=True,all_QT_areas_exact=True,completion_uses_exact_residual=True)


def _matches(frame,row,fields):
    selected=np.ones(len(frame),dtype=bool)
    for field in fields:
        if field in frame and field in row:
            if field in ('target_quantity','risk_bps','fee_per_child','deadline_seconds','reference_deadline_seconds'):
                selected &= np.isclose(frame[field],row[field])
            else:selected &= frame[field].eq(row[field]).to_numpy(bool)
    return frame.loc[selected]


def verify_saved_inference(study,*,quantity=200,operational_mode=None,track=None,deadline=None,risk=0.,fee=0.):
    """Recompute saved means, exact dates, multiplicity and fractional tails.

    Reads only verified CSV/JSON. It never invokes the simulator or fitted model.
    Conditional populations remain separate; there is no across-model ranking.
    """
    selector=dict(quantity=quantity,operational_mode=operational_mode,track=track,deadline=deadline,risk=risk,fee=fee)
    read=lambda name,**extra:study.table(name,**dict(selector,**extra))
    summary=read('policy_summary');daily=read('daily_policy_summary');raw=read('all_started_cases');checks=[]
    financial=verify_exact_identities(raw)
    checks.append(dict(check='exact_quantity_and_exposure',rows=financial['rows'],passed=True))
    scenario=['operational_mode','track','target_quantity','risk_bps','fee_per_child','deadline_seconds']
    anchors=study.source_anchors()
    for _,group in raw.groupby(scenario,observed=True):
        if not group.groupby('program_id').policy.nunique().eq(9).all():raise ValueError('Every started obligation needs all nine policies')
        if len(anchors):
            if set(group.program_id)!=set(anchors.program_id):raise ValueError('A scenario changed the frozen canonical anchor population')
            original=anchors.set_index('program_id')
            for row in group.drop_duplicates('program_id').to_dict('records'):
                anchor=original.loc[row['program_id']]
                for field in ('day','start_grid_id','start_ns','start_us'):
                    if str(row[field])!=str(anchor[field]):raise ValueError('Original routed source identity or clock changed: '+field)
            checks.append(dict(check='frozen_canonical_anchor_ids',rows=len(anchors),passed=True))
    metrics=('completed_target','completion_fraction','residual_fraction','target_wait_area_seconds','remaining_squared_seconds','held_exposure_seconds')
    for key,g in daily.groupby(scenario+['policy'],observed=True):
        row=dict(zip(scenario+['policy'],key));saved=_matches(summary,row,scenario+['policy'])
        if len(saved)!=1:raise ValueError('Expected one exact policy scenario summary')
        for metric in metrics:
            name='mean_'+metric
            np.testing.assert_allclose(float(saved.iloc[0][name]),float(g[name].mean()),rtol=1e-10,atol=1e-10,equal_nan=True)
            checks.append(dict(check='equal_date_'+metric,**row,passed=True))
    coverage=read('case_coverage');cross=read('cross_deadline_coverage',deadline=None)
    tails=read('cvar');tails=tails[tails.weighting.eq('equal_date')]
    for _,row in tails.iterrows():
        if row.cohort.startswith('cross_'):
            selected=_matches(cross,row,scenario[:-1]+['cohort'])
            ids=selected.loc[selected.included_in_common_cohort.fillna(False),'case_id']
        else:
            selected=_matches(coverage,row,scenario)
            flag='common_qualified_deadline_mark' if row.cohort=='common_observed_deadline_mark' else 'all_policies_completed'
            ids=selected.loc[selected[flag].fillna(False),'case_id']
        values=_matches(raw,row,scenario+['policy']);values=values[values.case_id.isin(ids)]
        result=empirical_tail(values[row.metric],values.day,float(row.alpha))
        for field in ('empirical_mean','var','cvar'):
            np.testing.assert_allclose(float(row[field]),result[field],rtol=1e-9,atol=1e-9,equal_nan=True)
        checks.append(dict(check='fractional_date_equal_CVaR',**{k:row[k] for k in scenario},policy=row.policy,alpha=row.alpha,cohort=row.cohort,passed=True))
    paircoverage=read('fastest_pairwise_case_coverage');pairmeans=read('fastest_pairwise_cost_summary');pairtails=read('fastest_pairwise_cvar')
    for _,row in pairmeans.iterrows():
        included=_matches(paircoverage,row,scenario+['cohort','model','reference_policy'])
        ids=included.loc[included.included_in_common_cohort.fillna(False),'case_id']
        group=_matches(raw,row,scenario);a=group[group.policy.eq(row.model)&group.case_id.isin(ids)].sort_values('case_id');b=group[group.policy.eq(row.reference_policy)&group.case_id.isin(ids)].sort_values('case_id')
        if len(a)!=len(b) or list(a.case_id)!=list(b.case_id) or not a.completed.all() or not b.completed.all():raise ValueError('Pairwise cost must retain identical completed obligations')
        ma=float(a.groupby('day').executed_shortfall_bps.mean().mean()) if len(a) else np.nan
        mb=float(b.groupby('day').executed_shortfall_bps.mean().mean()) if len(b) else np.nan
        for field,value in [('model_equal_date_mean_bps',ma),('reference_equal_date_mean_bps',mb),('equal_date_delta_bps',ma-mb)]:
            np.testing.assert_allclose(float(row[field]),value,rtol=1e-9,atol=1e-9,equal_nan=True)
        checks.append(dict(check='pair_specific_completed_means',model=row.model,cohort=row.cohort,passed=True))
        selected=_matches(pairtails,row,scenario+['cohort','model','reference_policy'])
        for _,tail in selected[selected.weighting.eq('equal_date')].iterrows():
            ta=empirical_tail(a.executed_shortfall_bps,a.day,float(tail.alpha));tb=empirical_tail(b.executed_shortfall_bps,b.day,float(tail.alpha))
            for field,value in [('model_cvar',ta['cvar']),('reference_cvar',tb['cvar']),('delta_cvar',ta['cvar']-tb['cvar'])]:
                np.testing.assert_allclose(float(tail[field]),value,rtol=1e-9,atol=1e-9,equal_nan=True)
            checks.append(dict(check='pair_specific_fractional_tail',model=row.model,cohort=row.cohort,alpha=tail.alpha,passed=True))
    tests=read('hypothesis_tests');effects=read('daily_paired_effects')
    for _,row in tests.iterrows():
        matched=_matches(effects,row,scenario+['cohort','metric','model','reference_policy']);matched=matched[matched.paired_cases.gt(0)]
        observed,p=exact_date_signflip(matched.mean_delta)
        np.testing.assert_allclose(float(row.observed_mean_delta),observed,rtol=1e-9,atol=1e-9,equal_nan=True)
        np.testing.assert_allclose(float(row.conditional_p_value),p,rtol=1e-12,atol=1e-12,equal_nan=True)
        checks.append(dict(check='exact_date_signflip',model=row.model,cohort=row.cohort,metric=row.metric,passed=True))
    for key,g in tests.groupby(scenario+['cohort','metric','contrast_family'],observed=True):
        expected=8 if key[-1]=='primary_fastest_8' else 6
        if not g.multiplicity_family_size.eq(expected).all():raise ValueError('Declared primary/nested within-deadline family changed')
        np.testing.assert_allclose(g.holm_adjusted_conditional_p,holm_family(g.conditional_p_value,expected),rtol=1e-12,atol=1e-12,equal_nan=True)
        checks.append(dict(check='within_Holm'+str(expected),passed=True))
    joint=read('joint_deadline_hypothesis_tests',deadline=None)
    for key,g in joint.groupby(scenario[:-1]+['cohort','metric','contrast_family'],observed=True):
        expected=32 if key[-1]=='primary_fastest_8' else 24
        if not g.joint_multiplicity_family_size.eq(expected).all():raise ValueError('Declared joint32/24 family changed')
        values=holm_family(g.conditional_p_value,expected)
        if not g.complete_supplied_deadline_grid.all():values[:]=np.nan
        np.testing.assert_allclose(g.joint_deadline_holm_adjusted_p,values,rtol=1e-12,atol=1e-12,equal_nan=True)
        checks.append(dict(check='joint_Holm'+str(expected),passed=True))
    ct=read('cross_deadline_comparisons',deadline=None);ce=read('cross_deadline_daily_effects',deadline=None)
    for _,row in ct.iterrows():
        chosen=_matches(ce,row,scenario+['cohort','metric','policy','reference_deadline_seconds']);chosen=chosen[chosen.paired_cases.gt(0)]
        observed,p=exact_date_signflip(chosen.mean_delta)
        np.testing.assert_allclose(float(row.observed_mean_delta),observed,rtol=1e-9,atol=1e-9,equal_nan=True)
        np.testing.assert_allclose(float(row.conditional_p_value),p,rtol=1e-12,atol=1e-12,equal_nan=True)
        checks.append(dict(check='cross_deadline_exact_date',policy=row.policy,passed=True))
    for _,g in ct.groupby(scenario[:-1]+['cohort','metric'],observed=True):
        if not g.multiplicity_family_size.eq(27).all():raise ValueError('Keep all27 reference-only cross-deadline contrasts')
        np.testing.assert_allclose(g.holm_adjusted_conditional_p,holm_family(g.conditional_p_value,27),rtol=1e-12,atol=1e-12,equal_nan=True)
        checks.append(dict(check='cross_deadline_Holm27',passed=True))
    return pd.DataFrame(checks)
