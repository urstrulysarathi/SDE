"""Adaptive experimental design using competing least-squares models."""
import math
from .discovery import FAMILIES, fit, basis, Hypothesis

GRID = tuple(i/16 for i in range(-32,33))

def assess(state):
    obs=state['observations']; n=len(obs); noise=max(state['noise'],1e-8)
    models=[]
    for family in FAMILIES:
        k=len(basis(family,0))
        if n<=k: continue
        try: h=fit(family,obs)
        except ValueError: continue
        rss=sum((h.predict(x)-y)**2 for x,y in obs)
        score=rss/noise**2+k*math.log(n)
        models.append((score,h,rss))
    models.sort(key=lambda m:m[0])
    if not models: return []
    weights=[math.exp(-min(1500,(m[0]-models[0][0])/2)) for m in models]
    total=sum(weights)
    return [{'hypothesis':m[1],'weight':w/total,'rss':m[2], 'inconsistent':m[2]>noise**2*(n+4*math.sqrt(2*n))} for m,w in zip(models,weights)]

def adaptive(state):
    obs=state['observations']; n=len(obs); remaining=state['remaining']; models=assess(state)
    if not remaining:
        return {'submit':models[0]['hypothesis'] if models else Hypothesis('linear',(sum(y for x,y in obs)/max(n,1),0.))}
    initial=(-2,2,0,-1,1)
    if n<len(initial): return {'experiment':initial[n]}
    best=models[0]
    # In noiseless worlds, require an extra observation beyond initial fitting.
    if state['noise']==0 and n>=6 and best['rss']<1e-16 and best['weight']>.999:
        return {'submit':best['hypothesis']}
    def utility(x):
        predictions=[m['hypothesis'].predict(x) for m in models]
        mean=sum(m['weight']*p for m,p in zip(models,predictions))
        disagreement=sum(m['weight']*(p-mean)**2 for m,p in zip(models,predictions))
        distance=min(abs(x-a) for a,b in obs)
        # Space filling prevents repeated sampling at a single disagreement peak.
        return disagreement/(max(state['noise'],.001)**2)+distance
    available=[x for x in GRID if all(abs(x-a)>1e-9 for a,b in obs)]
    return {'experiment':max(available or GRID,key=utility)}
