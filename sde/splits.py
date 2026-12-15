"""Exact law-disjoint mathematical splits (trusted dataset builder)."""
from .discovery import World

def law_key(seed):
    h=World(seed)._truth
    return h.family, h.coefficients

def disjoint_splits(count):
    if type(count) is not int or not 0 <= count <= 300:
        raise ValueError('count must be an integer in [0,300]')
    seen=set(); groups={}
    for name in ('train','validation','test'):
        seeds=[]; i=0
        while len(seeds)<count:
            seed=f'rc6:disjoint:{name}:{i}'; i+=1
            if i>100000: raise RuntimeError('split generation exhausted')
            key=law_key(seed)
            if key not in seen:
                seen.add(key); seeds.append(seed)
        groups[name]=seeds
    return groups
