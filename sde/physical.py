"""Idealized, unit-aware physical experiments. Trusted evaluator, not a sandbox."""
import math, random
from dataclasses import dataclass

@dataclass(frozen=True)
class Domain:
    inputs: tuple
    output: str
    parameter: str
    bounds: tuple
    formula: object
    inverse: object

DOMAINS = {
 'mechanics': Domain((('force_N',2.,20.),), 'acceleration_m_s2','mass_kg',(1.,5.),lambda x,p:x[0]/p,lambda x,y:x[0]/y),
 'thermodynamics': Domain((('heat_J',100.,1000.),('mass_kg',.5,2.)), 'temperature_change_K','specific_heat_J_kg_K',(400.,1000.),lambda x,p:x[0]/(x[1]*p),lambda x,y:x[0]/(x[1]*y)),
 'orbital': Domain((('radius_m',7e6,2e7),), 'period_s','mu_m3_s2',(3e14,5e14),lambda x,p:2*math.pi*math.sqrt(x[0]**3/p),lambda x,y:4*math.pi**2*x[0]**3/y**2),
 'kinetics': Domain((('time_s',1.,20.),('initial_mol_L',.5,2.)), 'concentration_mol_L','rate_s_inverse',(.01,.1),lambda x,p:x[1]*math.exp(-p*x[0]),lambda x,y:-math.log(y/x[1])/x[0]),
}
class PhysicalWorld:
    def __init__(self,domain,seed,budget=12,noise=0.):
        if domain not in DOMAINS or type(budget)!=int or not 1<=budget<=1024 or not math.isfinite(noise) or not 0<=noise<=.2: raise ValueError('Invalid configuration')
        self.domain=domain; self.spec=DOMAINS[domain]; self.budget=budget; self.noise=noise
        self._parameter=random.Random(f'parameter:{seed}').uniform(*self.spec.bounds)
        self._rng=random.Random(f'noise:{seed}'); self._history=[]; self._finished=False
        rng=random.Random(f'holdout:{seed}'); self._holdout=[tuple(rng.uniform(lo,hi) for _,lo,hi in self.spec.inputs) for _ in range(64)]
    def state(self):
        return dict(domain=self.domain,inputs=self.spec.inputs,output=self.spec.output,parameter=self.spec.parameter,bounds=self.spec.bounds,noise=self.noise,remaining=self.budget-len(self._history),observations=tuple(self._history))
    def observe(self,inputs):
        if self._finished or len(self._history)>=self.budget: raise RuntimeError('Experiment unavailable')
        x=tuple(float(v) for v in inputs)
        if len(x)!=len(self.spec.inputs) or any(not math.isfinite(v) or not lo<=v<=hi for v,(_,lo,hi) in zip(x,self.spec.inputs)): raise ValueError('Invalid inputs')
        y=self.spec.formula(x,self._parameter)*math.exp(self._rng.gauss(-self.noise**2/2,self.noise)); self._history.append((x,y)); return y
    def submit(self,parameter):
        if self._finished: raise RuntimeError('Already submitted')
        p=float(parameter)
        if not math.isfinite(p) or not self.spec.bounds[0]<=p<=self.spec.bounds[1]: raise ValueError('Invalid parameter')
        errors=[(self.spec.formula(x,p)/self.spec.formula(x,self._parameter)-1)**2 for x in self._holdout]
        rmse=math.sqrt(sum(errors)/len(errors)); self._finished=True
        return dict(relative_rmse=rmse,parameter_relative_error=abs(p/self._parameter-1),success=rmse<=max(1e-8,2*self.noise),experiments=len(self._history))

def reference_agent(state):
    spec=DOMAINS[state['domain']]; obs=state['observations']; noise=state['noise']
    if state['remaining'] and (noise or not obs):
        # Longer reaction time improves rate identifiability under relative noise.
        return {'experiment':tuple(hi if name=='time_s' else (lo+hi)/2 for name,lo,hi in spec.inputs)}
    # Correct log-normal observation bias before estimating in log-output space.
    corrected=[(x,y*math.exp(noise**2/2)) for x,y in obs]
    if state['domain']=='kinetics': p=sum(x[0]*math.log(x[1]/y) for x,y in corrected)/sum(x[0]**2 for x,y in corrected)
    else: p=math.exp(sum(math.log(spec.inverse(x,y)) for x,y in corrected)/len(corrected))
    return {'submit':min(spec.bounds[1],max(spec.bounds[0],p))}

def run_physical(world,agent=reference_agent):
    trace=[]
    for _ in range(world.budget+1):
        action=agent(world.state())
        if set(action)=={'experiment'}:
            x=tuple(action['experiment']); trace.append(dict(inputs=x,output=world.observe(x)))
        elif set(action)=={'submit'}:
            return dict(schema_version=1,domain=world.domain,noise=world.noise,budget=world.budget,observations=trace,hypothesis={world.spec.parameter:action['submit']},result=world.submit(action['submit']))
        else: raise ValueError('Invalid action')
    raise RuntimeError('Agent did not submit')
