"""Train-only fitted diagnostics and strictly causal history repair.

Evaluation labels never pass through this repair path. Statistical rarity alone
does not authorize changing an observation. No model or training code lives here.
"""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
from scipy.interpolate import BarycentricInterpolator
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import RobustScaler, StandardScaler

FEATURES = ['SOH'] + [f'HF{i}' for i in range(1, 9)]
KEY = ['battery_id', 'cycle']

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def split_map(cfg):
    pairs = [(b, s) for s, bs in cfg['split'].items() for b in bs]
    if len({b for b, _ in pairs}) != len(pairs):
        raise ValueError('Battery occurs in multiple splits')
    return dict(pairs)

def prepare(raw, cfg):
    d = raw.sort_values(KEY).reset_index(drop=True).copy()
    if d.duplicated(KEY).any():
        raise ValueError('Duplicate observation identity')
    d['split'] = d.battery_id.map(split_map(cfg))
    if d.split.isna().any():
        raise ValueError('Unassigned battery')
    # No compaction of original cycle indices. All boundaries are explicit.
    change = (d.battery_id.ne(d.battery_id.shift()) |
              d.source_file.ne(d.source_file.shift()) |
              d.session_boundary_before.astype(bool) |
              d.raw_cycle_gap_before.ne(0) |
              d.raw_cycle.diff().ne(1) | d.cycle.diff().ne(1))
    d['segment'] = change.cumsum().astype(int)
    return d

def evaluation_labels(d):
    labels = d[KEY + ['split','source_file','source_sheet','raw_cycle','row_first','row_last','source_sha256']].copy()
    labels['capacity_raw_Ah'] = d.capacity
    labels['SOH_raw'] = d.SOH
    reasons = []
    for r in d.itertuples():
        why = []
        if not np.isfinite(r.SOH): why.append('unreliable_or_missing_discharge')
        if 'charge_protocol_warning' in str(r.extraction_warnings): why.append('charge_protocol_warning')
        if r.session_boundary_before: why.append('session_initial_state_uncertain')
        reasons.append(';'.join(why))
    labels['invalid_reason'] = reasons
    labels['label_valid'] = labels.invalid_reason.eq('')
    return labels

def physical_history(d):
    x = d[FEATURES].copy()
    reasons = pd.DataFrame('', index=d.index, columns=FEATURES)
    for f in FEATURES:
        reasons.loc[~np.isfinite(x[f]), f] = 'extraction_missing'
    lab = evaluation_labels(d)
    reasons.loc[~lab.label_valid, 'SOH'] = lab.loc[~lab.label_valid, 'invalid_reason']
    x.loc[~lab.label_valid, 'SOH'] = np.nan
    bad_eff = x.HF3.notna() & ((x.HF3 <= 0) | (x.HF3 > 1))
    x.loc[bad_eff, 'HF3'] = np.nan
    reasons.loc[bad_eff, 'HF3'] = 'energy_ratio_outside_physical_interval'
    return x, reasons

def repair_history(d, cfg):
    x, reasons = physical_history(d)
    clean = x.copy()
    records = []
    limit = cfg['repair']['max_gap_cycles']
    for _, group in d.groupby('segment', sort=False):
        for f in FEATURES:
            last = None
            for i in group.index:
                t = int(d.at[i, 'cycle'])
                value = x.at[i, f]
                neighbors = []
                action = 'retained'
                if np.isfinite(value):
                    last = (t, float(value))
                elif last is not None and 0 < t-last[0] <= limit:
                    clean.at[i, f] = last[1]
                    neighbors = [last[0]]
                    action = 'history_hold'
                else:
                    action = 'unresolved_no_recent_history'
                records.append({'battery_id':d.at[i,'battery_id'],'cycle':t,'feature':f,
                                'split':d.at[i,'split'],'raw_value':d.at[i,f],
                                'clean_value':clean.at[i,f],'reason':reasons.at[i,f],
                                'action':action,'neighbor_cycles':json.dumps(neighbors),
                                'neighbor_max_cycle':max(neighbors) if neighbors else np.nan,
                                'segment':int(d.at[i,'segment'])})
    result = d.copy()
    result[FEATURES] = clean
    result['capacity'] = result.SOH * 1.1
    return result, pd.DataFrame(records).sort_values(KEY+['feature']).reset_index(drop=True)

def diagnostic_inputs(d, cfg):
    """Current observed level + departure from prior observed rolling median."""
    x, _ = physical_history(d)
    result = {}
    for f in FEATURES:
        prior = x[f].groupby(d.segment).transform(
            lambda s: s.shift(1).rolling(cfg['isolation_forest']['context'],
                                         min_periods=cfg['isolation_forest']['min_context']).median())
        result[f] = np.column_stack([x[f].to_numpy(), (x[f]-prior).to_numpy()])
    return result

def fit_detectors(d, cfg):
    inputs = diagnostic_inputs(d, cfg)
    assets, sources = {}, []
    p = cfg['isolation_forest']
    for f, values in inputs.items():
        mask = d.split.eq('train').to_numpy() & np.isfinite(values).all(axis=1)
        if mask.sum() < 2: raise ValueError(f'Not enough training observations: {f}')
        scale = RobustScaler().fit(values[mask])
        model = IsolationForest(**{k:p[k] for k in ['n_estimators','max_samples','contamination','random_state','n_jobs']})
        model.fit(scale.transform(values[mask]))
        assets[f] = {'scale':scale,'model':model}
        for r in d.loc[mask, KEY+['split']].itertuples(index=False):
            sources.append(dict(asset=f'IF_{f}',battery_id=r.battery_id,cycle=r.cycle,split=r.split))
    return assets, pd.DataFrame(sources)

def score_detectors(d, cfg, assets):
    result=[]
    for f, values in diagnostic_inputs(d,cfg).items():
        mask = np.isfinite(values).all(axis=1)
        scores = np.full(len(d),np.nan)
        scores[mask] = assets[f]['model'].decision_function(assets[f]['scale'].transform(values[mask]))
        for i,r in enumerate(d.itertuples()):
            result.append(dict(battery_id=r.battery_id,cycle=r.cycle,feature=f,
                               IF_score=scores[i],IF_flag=bool(scores[i]<0),IF_evaluable=bool(mask[i])))
    return pd.DataFrame(result)

def lagrange_candidate(nodes, values, target, cfg):
    """Causal extrapolation, with local coordinates and explicit conditioning guard."""
    x=np.asarray(nodes,float); y=np.asarray(values,float)
    if len(x)<2 or len(np.unique(x))!=len(x) or not np.all(x<target):
        return np.nan,'invalid_nodes',np.inf
    if target-x[-1]>cfg['repair']['max_gap_cycles'] or x[-1]-x[0]>cfg['repair']['candidate_max_nodes_span']:
        return np.nan,'span_or_gap',np.inf
    x=x-x[-1]; t=target-nodes[-1]
    weights=np.array([np.prod([(t-x[j])/(x[i]-x[j]) for j in range(len(x)) if j!=i]) for i in range(len(x))])
    amp=float(abs(weights).sum())
    if amp>cfg['repair']['candidate_max_weight_l1']: return np.nan,'ill_conditioned',amp
    # The polynomial is evaluated with fixed nodes; no random weight construction.
    value=float(np.dot(weights,y))
    if not np.isfinite(value): return np.nan,'nonfinite',amp
    span=max(float(np.ptp(y)), abs(float(y[-1]))*0.01, 1e-10)
    if abs(value-y[-1])>2*span or value<=0:
        return np.nan,'overshoot_or_nonpositive',amp
    return value,'accepted',amp

def compare_repairs(d,cfg):
    """Mask genuine TRAIN observations only; never use their value as a node."""
    x,_=physical_history(d)
    records=[]
    for _, group in d[d.split.eq('train')].groupby('segment'):
        for f in FEATURES:
            for j in range(3,len(group)):
                # Reproducible sparse anchors; evaluate isolated 1/2/3-cycle gaps.
                if j%7: continue
                for gap in [1,2,3]:
                    if j+gap>len(group): continue
                    prev=group.index[:j]
                    prev=prev[np.isfinite(x.loc[prev,f])]
                    if len(prev)<3: continue
                    i=group.index[j+gap-1];truth=x.at[i,f]
                    if not np.isfinite(truth): continue
                    t=int(d.at[i,'cycle']);last=prev[-1]
                    if t-int(d.at[last,'cycle'])>3: continue
                    base=dict(battery_id=d.at[i,'battery_id'],cycle=t,feature=f,gap=gap,truth=truth)
                    records.append(dict(**base,method='hold',value=x.at[last,f],status='accepted',weight_l1=1.,error=abs(x.at[last,f]-truth)))
                    for degree in cfg['repair']['lagrange_candidate_degrees']:
                        nodes=prev[-degree-1:]
                        value,status,amp=lagrange_candidate(d.loc[nodes,'cycle'].tolist(),x.loc[nodes,f].to_numpy(),t,cfg)
                        records.append(dict(**base,method=f'lagrange_degree_{degree}',value=value,status=status,weight_l1=amp,
                                            error=abs(value-truth) if np.isfinite(value) else np.nan))
    return pd.DataFrame(records)

def fit_normalizer(clean,index):
    counts={}
    for r in index[index.split.eq('train')].itertuples():
        for c in json.loads(r.history_cycles):
            key=(r.battery_id,c);counts[key]=counts.get(key,0)+1
    table=clean.set_index(KEY).loc[list(counts)].reset_index()
    table['history_window_uses']=[counts[(r.battery_id,r.cycle)] for r in table.itertuples()]
    scaler=StandardScaler().fit(table[FEATURES].to_numpy())
    return scaler,table

def inverse_soh(values,scaler):
    return np.asarray(values)*scaler.scale_[0]+scaler.mean_[0]
