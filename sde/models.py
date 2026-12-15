"""JSON-only model protocol; remote models receive public observations only."""

from .transport_security import (
    request_json,
    validate_endpoint,
    validate_action,
    MAX_ACTION_LENGTH
)
import json, math, urllib.request, urllib.parse
from dataclasses import asdict
from .discovery import World, Hypothesis, basis, baseline
from .physical import PhysicalWorld, reference_agent

SYSTEM = (
    'You are a scientific investigator. '
    'Return exactly one JSON object. No markdown. '
    'Perform only ONE experiment per response. '
    'Use observations to estimate the unknown law or parameter. '
    'For mathematics use {"experiment": number} or '
    '{"submit":{"family": string,"coefficients":[numbers]}}. '
    'Basis order: linear [1,x], quadratic [1,x,x^2], '
    'cubic [1,x,x^2,x^3], exponential [1,exp(x)], '
    'sinusoidal [1,sin(x),cos(x)]. '
    'For physical tasks, provide exactly one number per '
    'input variable, in the listed input order. '
    'Input bounds are NOT separate input variables. '
    'For orbital mechanics, a valid experiment is '
    '{"experiment":[10000000]}. '
    'Never provide multiple orbital radii in one action. '
    'For physical tasks submit using {"submit":number}. '
    'Use the appropriate scientific equation. '
    'When the remaining budget is zero, submit your answer.'
)
def number(x):
    if type(x) not in (int,float) or not math.isfinite(x): raise ValueError('Expected finite number')
    return x

def parse(raw, physical):
    a = validate_action(raw)
    if not isinstance(a,dict): raise ValueError('Expected object')
    if set(a)=={'experiment'}:
        x=a['experiment']
        if physical:
            if not isinstance(x,list): raise ValueError('Expected input list')
            return 'experiment',tuple(map(number,x))
        return 'experiment',number(x)
    if set(a)=={'submit'}:
        h=a['submit']
        if physical: return 'submit',number(h)
        if not isinstance(h,dict) or set(h)!={'family','coefficients'}: raise ValueError('Invalid hypothesis')
        if not isinstance(h['family'],str) or not isinstance(h['coefficients'],list): raise ValueError('Invalid hypothesis')
        c=tuple(map(number,h['coefficients']))
        if len(c)!=len(basis(h['family'],0)): raise ValueError('Wrong coefficient count')
        return 'submit',Hypothesis(h['family'],c)
    raise ValueError('Expected exactly one action')

class ChatEndpoint:
    """Restricted OpenAI-compatible model transport."""

    def __init__(
        self, url, model, key=None, timeout=60
    ):
        self.url = validate_endpoint(url)
        self.model = model
        self.key = key
        self.timeout = timeout

    def __call__(self, messages):
        headers = {}

        if self.key:
            headers["Authorization"] = (
                "Bearer " + self.key
            )

        data = request_json(
            url=self.url,
            payload={
                "model": self.model,
                "messages": messages,
                "temperature": 0,
                "stream": False
            },
            headers=headers,
            timeout=self.timeout
        )

        content = data["choices"][0]["message"]["content"]

        if not isinstance(content, str):
            raise ValueError("Invalid model response")

        if len(content) > MAX_ACTION_LENGTH:
            raise ValueError("Model response too large")

        return content

class ReferenceTransport:
    """Deterministic protocol fixture, NOT a language model."""
    def __call__(self,messages):
        state=json.loads(messages[-1]['content'])['state']
        a=reference_agent(state) if isinstance(state['domain'],str) else baseline(state)
        if isinstance(a.get('submit'),Hypothesis): a['submit']=asdict(a['submit'])
        return json.dumps(a)

def run_model(world,transport,max_invalid=3):
    physical=isinstance(world,PhysicalWorld)
    trace=[]; invalid=0; feedback=None
    for turn in range(world.budget+1+max_invalid):
        state=world.state()
        messages=[{'role':'system','content':SYSTEM},{'role':'user','content':json.dumps({'state':state,'previous_error':feedback},allow_nan=False)}]
        try: raw=transport(messages)
        except Exception as e:
            return dict(status='transport_error',error=type(e).__name__,trace=trace,result=None)
        try:
            kind,value=parse(raw,physical)
            if kind=='experiment':
                y=world.observe(value); trace.append({'action':raw,'observation':y}); feedback=None
            else:
                result=world.submit(value); trace.append({'action':raw}); return dict(status='submitted',trace=trace,result=result)
        except (ValueError,TypeError,KeyError,RuntimeError,OverflowError,RecursionError) as e:
            invalid+=1; feedback='Invalid action or unavailable experiment; follow schema and bounds.'
            trace.append({'error':feedback})
            if invalid>=max_invalid: break
    return dict(status='invalid_limit',trace=trace,result=None)
