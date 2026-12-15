"""Single-use evaluation sessions. Remote text agents only; not a code sandbox."""
import json, secrets, math
from .discovery import World
from .physical import PhysicalWorld
from .models import parse, SYSTEM

class Session:
    def __init__(self, domain='math', noise=0, budget=12, *, seed=None):
        seed=secrets.randbits(128) if seed is None else seed
        self._world=World(seed,budget,noise) if domain=='math' else PhysicalWorld(domain,seed,budget,noise)
        self._physical=domain!='math'; self._closed=False; self._invalid=0
    def state(self):
        if self._closed: raise RuntimeError('Session closed')
        return json.loads(json.dumps(self._world.state(),allow_nan=False))
    def step(self, raw):
        if self._closed: return {'status':'closed'}
        try:
            kind,value=parse(raw,self._physical)
            if kind=='experiment': return {'status':'observed','observation':self._world.observe(value)}
            result=self._world.submit(value); self._closed=True
            # No score oracle during evaluation. Return score only to trusted caller.
            return {'status':'submitted','result':result}
        except (ValueError,TypeError,KeyError,RuntimeError,OverflowError,RecursionError):
            self._invalid+=1
            if self._invalid>=3: self._closed=True
            return {'status':'closed' if self._closed else 'invalid'}

def evaluate(transport, domain='math', noise=0, budget=12, *, seed=None):
    session=Session(domain,noise,budget,seed=seed); trace=[]; feedback=None
    for _ in range(budget+4):
        messages=[{'role':'system','content':SYSTEM},{'role':'user','content':json.dumps({'state':session.state(),'previous_error':feedback},allow_nan=False)}]
        try: raw=transport(messages)
        except Exception: return {'status':'transport_error','trace':trace}
        response=session.step(raw)
        if response['status'] in ('submitted','closed'): return {**response,'trace':trace}
        trace.append(response)
        feedback = "Invalid action; follow schema and bounds." if response["status"] == "invalid" else None
    return {'status':'limit','trace':trace}

def split_seeds(count, namespace):
    """Deterministic disjoint episode identifiers, not a guarantee of unique laws."""
    if namespace not in ('train','validation','test') or type(count)!=int or count<0: raise ValueError('Invalid split')
    return [f'rc5:{namespace}:{i}' for i in range(count)]

def audit_overlap(groups):
    seen=set(); duplicates=set()
    for group in groups:
        current=set(group); duplicates.update(seen & current); seen.update(current)
    return sorted(duplicates)
