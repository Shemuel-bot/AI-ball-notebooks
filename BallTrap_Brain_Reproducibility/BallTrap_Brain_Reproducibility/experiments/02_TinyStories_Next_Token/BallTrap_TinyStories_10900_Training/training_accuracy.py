import ctypes as ct
from pathlib import Path

import numpy as np

import benchmark as b
from direction_trainer import Counts

ROOT = Path(__file__).resolve().parent
DEPTH = 30


def windows(stories, size, opening):
    blocks, labels = [], []
    for story in stories:
        padded = np.concatenate((np.full(DEPTH, size, dtype=np.int32), story.astype(np.int32)))
        blocks.append(np.lib.stride_tricks.sliding_window_view(padded, DEPTH)[opening:])
        labels.append(np.append(story,b.EOS)[opening:])
    return np.concatenate(blocks), np.concatenate(labels)


def tables(train, y, test, size, discounts):
    vocab_radix=size+1
    last_train=np.zeros(len(train),dtype=np.int64)
    last_test=np.zeros(len(test),dtype=np.int64)
    highest=np.zeros(len(test),dtype=np.uint8)
    test_lookup=np.zeros(len(test),dtype=np.uint32)
    parents=np.zeros(0,dtype=np.uint32)
    built=[None]
    base=None
    for length in range(1,DEPTH+1):
        lookup, last_train=np.unique(last_train*vocab_radix+train[:,-length],return_inverse=True)
        searched=last_test*vocab_radix+test[:,-length]
        matched, nz=Counts.matching(lookup,searched)
        highest[nz]=length
        test_lookup[nz]=matched[nz]
        last_test=np.where(nz,matched,-1)
        scored=Counts.from_events(last_train,y,size)
        if length==1:
            base=np.bincount(scored.tokens,minlength=size).astype(np.float64)
            base/=base.sum()
        else:
            group=(lookup[scored.pairs//size]//vocab_radix)
            unique,count=np.unique(group*size+scored.tokens,return_counts=True)
            built.append(csr(Counts(unique,count,size),parents,discounts[min(length-2,4)]))
        parents=(lookup//vocab_radix).astype(np.uint32)
    built.append(csr(scored,parents,discounts[4]))
    return built,base,last_train,highest,test_lookup


def csr(table, parent, discount):
    np.testing.assert_array_equal(table.keys,np.arange(len(parent)))
    counts=table.counts
    cursors=table.starts
    n_types=np.column_stack([
        np.add.reduceat(counts==1,cursors),
        np.add.reduceat(counts==2,cursors),
        np.add.reduceat(counts>=3,cursors),
    ])
    backoff=(n_types*discount).sum(axis=1)/table.totals
    votes=(counts-discount[np.minimum(counts,3)-1])/np.repeat(table.totals,table.types)
    return (parent,np.r_[cursors,len(counts)].astype(np.uint32),
            table.tokens.astype(np.uint16),votes,backoff)


class Level(ct.Structure):
    _fields_=[(name,ct.c_void_p) for name in ('parent','starts','tokens','votes','backoff')]


def predictor(tables, base):
    c_levels=(Level*len(tables))()
    for i,table in enumerate(tables[1:],1):
        c_levels[i]=Level(*(arr.ctypes.data for arr in table))
    library=ct.CDLL(str((ROOT/'score_sparse.so').resolve()))
    native=library.predict_sparse
    native.argtypes=[ct.POINTER(Level),ct.c_void_p,ct.c_uint32,ct.c_void_p,ct.c_void_p,ct.c_uint32,ct.c_void_p]
    native.restype=None
    def run(depth,ids):
        depth=np.ascontiguousarray(depth,dtype=np.uint8)
        ids=np.ascontiguousarray(ids,dtype=np.uint32)
        emitted=np.empty(len(ids),dtype=np.uint16)
        native(c_levels,base.ctypes.data,len(base),depth.ctypes.data,ids.ctypes.data,len(ids),emitted.ctypes.data)
        return emitted
    return run


def reference(levels,base,depth,ids,*,return_probabilities=False):
    p=np.tile(base,(len(ids),1))
    lengths=len(levels)-1
    paths=np.zeros((lengths+1,len(ids)),dtype=np.uint32)
    paths[depth,np.arange(len(ids))]=ids
    for d in range(lengths,1,-1):
        rows=np.flatnonzero(depth>=d)
        paths[d-1,rows]=levels[d][0][paths[d,rows]]
    for d in range(1,lengths+1):
        _,starts,tokens,votes,backoff=levels[d]
        rows=np.flatnonzero(depth>=d)
        nodes=paths[d,rows]
        p[rows]*=backoff[nodes,None]
        for row,node in zip(rows,nodes):
            first,last=starts[node:node+2]
            p[row,tokens[first:last]]+=votes[first:last]
    return p if return_probabilities else p.argmax(axis=1)


def metrics(winner, labels):
    n=int(np.count_nonzero((winner==labels)&(labels!=b.UNK)))
    return dict(correct=n,total=len(labels),accuracy=n/len(labels))
