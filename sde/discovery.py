"""Procedural one-dimensional discovery tasks; evaluator stays trusted."""
import math, random, json
from dataclasses import dataclass, asdict

FAMILIES = ('linear','quadratic','cubic','exponential','sinusoidal')
def basis(family,x):
    return {'linear':lambda:[1,x], 'quadratic':lambda:[1,x,x*x], 'cubic':lambda:[1,x,x*x,x**3], 'exponential':lambda:[1,math.exp(x)], 'sinusoidal':lambda:[1,math.sin(x),math.cos(x)]}[family]()
@dataclass(frozen=True)
class Hypothesis:
    family: str
    coefficients: tuple
    def predict(self,x):
        b=basis(self.family,x)
        if len(b)!=len(self.coefficients) or not all(math.isfinite(c) for c in self.coefficients): raise ValueError('Invalid coefficients')
        return sum(c*v for c,v in zip(self.coefficients,b))

class World:
    def __init__(self,seed,budget=12,noise=0.,family=None):
        if type(budget)!=int or not 1<=budget<=1024 or not math.isfinite(noise) or noise<0: raise ValueError('Invalid configuration')
        rng=random.Random(seed); family=family or rng.choice(FAMILIES)
        if family not in FAMILIES: raise ValueError('Unknown family')
        self._truth=Hypothesis(family,tuple(rng.choice((-3,-2,-1,1,2,3)) for _ in basis(family,0)))
        self._rng=random.Random(f'noise:{seed}'); self._holdout=random.Random(f'holdout:{seed}')
        self._points=tuple(self._holdout.uniform(-2,2) for _ in range(64))
        self.budget=budget; self.noise=noise; self._history=[]; self._finished=False
    @property
    def history(self): return tuple(self._history)
    @property
    def remaining(self): return self.budget-len(self._history)
    def observe(self,x):
        if self._finished or not self.remaining: raise RuntimeError('Experiment unavailable')
        x=float(x)
        if not math.isfinite(x) or abs(x)>2: raise ValueError('Input outside [-2,2]')
        y=self._truth.predict(x)+self._rng.gauss(0,self.noise)
        self._history.append((x,y)); return y
    def state(self): return {'domain':[-2,2],'families':list(FAMILIES),'remaining':self.remaining,'noise':self.noise,'observations':self.history}
    def submit(self,h):
        if self._finished: raise RuntimeError('Already submitted')
        if not isinstance(h,Hypothesis): raise ValueError('Expected Hypothesis')
        if any(abs(c)>1e6 for c in h.coefficients): raise ValueError('Coefficient limit')
        errors=[(h.predict(x)-self._truth.predict(x))**2 for x in self._points]
        rmse=math.sqrt(sum(errors)/len(errors)); self._finished=True
        return {'rmse':rmse,'success':rmse<=max(1e-6,2*self.noise),'experiments':len(self.history),'family_match':h.family==self._truth.family}

def fit(family,observations):
    # Modified Gram-Schmidt least squares, no external dependencies.
    rows=[basis(family,x) for x,y in observations]; ys=[y for x,y in observations]; n=len(rows[0]); q=[]; r=[[0.]*n for _ in range(n)]
    for j in range(n):
        v=[row[j] for row in rows]
        for i in range(j):
            r[i][j]=sum(a*b for a,b in zip(q[i],v)); v=[a-r[i][j]*b for a,b in zip(v,q[i])]
        r[j][j]=math.sqrt(sum(a*a for a in v))
        if r[j][j]<1e-10: raise ValueError('Rank deficient')
        q.append([a/r[j][j] for a in v])
    c=[sum(a*b for a,b in zip(col,ys)) for col in q]
    for i in reversed(range(n)): c[i]=(c[i]-sum(r[i][j]*c[j] for j in range(i+1,n)))/r[i][i]
    return Hypothesis(family,tuple(c))

def baseline(state):
    """Pure state-to-action reference agent; compare candidates on held-out observations."""
    obs=state['observations']; n=len(obs)
    if state['remaining'] and n<12:
        return {'experiment':[-2,2,0,-1,1,-1.5,1.5,-.5,.5,-1.75,1.75,.25][n]}
    if n<6: return {'submit':Hypothesis('linear',(0.,0.))}
    train=obs[:max(4,n-3)]; valid=obs[len(train):]
    candidates=[]
    for f in FAMILIES:
        try:
            h=fit(f,train); mse=sum((h.predict(x)-y)**2 for x,y in valid)/len(valid)
            candidates.append((mse+1e-10*len(h.coefficients),f))
        except ValueError: pass
    return {'submit':fit(min(candidates)[1],obs)}

def run_episode(world,agent=baseline):
    """Trusted runner; agent receives observations only, not the World object."""
    trace=[]
    for _ in range(world.budget+1):
        action=agent(world.state())
        if set(action)=={'experiment'}:
            x=action['experiment']; y=world.observe(x); trace.append({'x':float(x),'y':y})
        elif set(action)=={'submit'}:
            h=action['submit']; return {'schema_version':1,'noise':world.noise,'budget':world.budget,'observations':trace,'hypothesis':asdict(h),'result':world.submit(h)}
        else: raise ValueError('Invalid action')
    raise RuntimeError('Agent did not submit')

def export_jsonl(records,path):
    with open(path,'w',encoding='utf8') as f:
        for record in records: f.write(json.dumps(record,allow_nan=False)+'\n')
