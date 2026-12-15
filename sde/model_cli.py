import argparse,json,os
from .models import ChatEndpoint,ReferenceTransport
from .secure import evaluate
from .discovery import World
from .physical import PhysicalWorld,DOMAINS

def main():
    p=argparse.ArgumentParser(); p.add_argument('--model'); p.add_argument('--url',default='http://localhost:11434/v1/chat/completions'); p.add_argument('--reference',action='store_true'); p.add_argument('--domain',choices=['math',*DOMAINS],default='math'); p.add_argument('--seed',type=int,default=None); p.add_argument('--noise',type=float,default=0); p.add_argument('--output'); a=p.parse_args()
    if not a.reference and not a.model: p.error('Specify --model or --reference')
    transport=ReferenceTransport() if a.reference else ChatEndpoint(a.url,a.model,os.getenv('SDE_API_KEY'))
    result=evaluate(transport,domain=a.domain,noise=a.noise,seed=a.seed); result.update(model='reference fixture' if a.reference else a.model,domain=a.domain,seed=a.seed,noise=a.noise)
    text=json.dumps(result,indent=2,allow_nan=False)
    if a.output:
        with open(a.output,'w') as f: f.write(text+'\n')
    print(text)
    return 0 if result['status']=='submitted' else 1
if __name__=='__main__': raise SystemExit(main())
