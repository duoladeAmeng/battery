"""Auditable fixed windows; X is history only, Y is untouched observed SOH."""
from ..paths import dataset_paths
import json
import numpy as np
import pandas as pd
import joblib
from torch.utils.data import Dataset
from .preprocess import FEATURES, KEY, inverse_soh

INDEX_COLUMNS=['sample_id','split','battery_id','L','H','origin_cycle','history_start','history_end',
               'target_start','target_end','history_cycles','target_cycles','label_mask','source_file',
               'history_raw_cycles','target_raw_cycles','origin_datetime','target_end_datetime']

def build_index(clean,labels,cfg):
    if not clean[KEY].equals(labels[KEY]): raise ValueError('Label identity order differs')
    rows=[]; rejected=[]
    length=cfg['windows']['L']; stride=cfg['windows']['stride']
    for battery,g in clean.groupby('battery_id',sort=False):
        ix=g.index.to_numpy()
        for horizon in cfg['windows']['horizons']:
            for start in range(0,len(g)-length-horizon+1,stride):
                hist=ix[start:start+length];target=ix[start+length:start+length+horizon]
                all_ix=np.r_[hist,target];block=clean.loc[all_ix]
                reasons=[]
                if not cfg['windows'].get('allow_cross_segment', False) and block.segment.nunique()!=1: reasons.append('session_or_raw_cycle_boundary')
                if not np.isfinite(clean.loc[hist,FEATURES].to_numpy()).all(): reasons.append('unresolved_history')
                if not labels.loc[target,'label_valid'].all(): reasons.append('invalid_real_label')
                base=dict(battery_id=battery,split=g.split.iloc[0],L=length,H=horizon,origin_cycle=int(clean.at[hist[-1],'cycle']))
                if reasons:
                    rejected.append(dict(**base,reasons=';'.join(reasons)));continue
                hc=clean.loc[hist,'cycle'].astype(int).tolist();tc=clean.loc[target,'cycle'].astype(int).tolist()
                rows.append(dict(**base,sample_id=f'{battery}_L{length}_H{horizon}_O{hc[-1]:04d}',
                                 history_start=hc[0],history_end=hc[-1],target_start=tc[0],target_end=tc[-1],
                                 history_cycles=json.dumps(hc),target_cycles=json.dumps(tc),label_mask=json.dumps([True]*horizon),
                                 source_file=block.source_file.iloc[0],
                                 history_raw_cycles=json.dumps(clean.loc[hist,'raw_cycle'].astype(int).tolist()),
                                 target_raw_cycles=json.dumps(clean.loc[target,'raw_cycle'].astype(int).tolist()),
                                 origin_datetime=clean.at[hist[-1],'end_datetime'],target_end_datetime=clean.at[target[-1],'end_datetime']))
    return pd.DataFrame(rows,columns=INDEX_COLUMNS),pd.DataFrame(rejected)

class WindowDataset(Dataset):
    """Returns float32 X [L,9], normalized Y [H,1], raw Y and provenance.

    No training loop here. DataLoader's default collator handles this dictionary.
    A missing requested horizon raises, rather than silently switching protocol.
    """
    def __init__(self,root,split,horizon):
        processed, assets = dataset_paths(root)
        self.index=pd.read_csv(processed/'window_index.csv')
        self.index=self.index[(self.index.split==split)&(self.index.H==horizon)].reset_index(drop=True)
        if self.index.empty: raise ValueError(f'No accepted windows: {split}, H={horizon}; inspect window_counts.csv')
        self.clean=pd.read_csv(processed/'cleaned_cycle_features.csv').set_index(KEY)
        self.labels=pd.read_csv(processed/'evaluation_labels.csv').set_index(KEY)
        self.scaler=joblib.load(assets/'normalizer.joblib')

    def __len__(self): return len(self.index)

    def __getitem__(self,i):
        r=self.index.iloc[i]
        history=[(r.battery_id,c) for c in json.loads(r.history_cycles)]
        target=[(r.battery_id,c) for c in json.loads(r.target_cycles)]
        x=self.scaler.transform(self.clean.loc[history,FEATURES].to_numpy()).astype(np.float32)
        raw=self.labels.loc[target,'SOH_raw'].to_numpy()[:,None]
        y=((raw-self.scaler.mean_[0])/self.scaler.scale_[0]).astype(np.float32)
        return {'X':x,'Y':y,'Y_raw':raw.astype(np.float32),'label_mask':np.ones((len(target),1),dtype=bool),
                'sample_id':r.sample_id,'battery_id':r.battery_id,
                'history_cycles':np.array([c for _,c in history]),'target_cycles':np.array([c for _,c in target])}

    def inverse_soh(self,values): return inverse_soh(values,self.scaler)

