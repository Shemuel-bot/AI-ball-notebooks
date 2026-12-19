"""Fast address computation for the original BallTrapBrain geometry.

Used only for training/evaluation. The brain still executes the original
BallTrapBrain.start_nodes and BallTrapBrain.walk when using compute_input.
"""
import json
import numpy as np

def load_rows(path):
    if str(path).lower().endswith('.parquet'):
        from parquet_reader_min import read
        rows,_=read(str(path))
    else:
        with open(path,encoding='utf-8') as f:
            rows=[json.loads(s) for s in f if s.strip()]
    return ([r for r in rows if str(r.get('unique_id','')).startswith('train/')],
            [r for r in rows if str(r.get('unique_id','')).startswith('test/')])

def hash_positions(brain,problems):
    """Same hashes as the unmodified BallTrapBrain.start_nodes for single chars."""
    lengths=np.fromiter((len(p) for p in problems),dtype=np.int64,count=len(problems))
    ends=np.r_[0,np.cumsum(lengths)]
    NP=int(ends[-1])
    ids=np.fromiter((brain.index[c] for p in problems for c in p),dtype=np.int64,count=NP)
    pos=np.arange(NP,dtype=np.int64)-np.repeat(ends[:-1],lengths)
    local=brain.hash_start_positions[ids].astype(np.int64)
    for delta in range(-brain.hash_radius,brain.hash_radius+1):
        if delta==0:continue
        valid=(pos+delta>=0)&(pos+delta<np.repeat(lengths,lengths))
        nb=ids[np.clip(np.arange(NP,dtype=np.int64)+delta,0,NP-1)]
        local+=np.where(valid,brain.hash_directions[delta+brain.hash_radius,nb],0)
    nodes=pos*brain.local_D+(local%brain.local_D)
    return nodes.astype(np.int32 if brain.D<2**31 else np.int64),ends
