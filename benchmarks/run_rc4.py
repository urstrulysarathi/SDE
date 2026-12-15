import json
from sde.models import run_model,ReferenceTransport
from sde.discovery import World
from sde.physical import PhysicalWorld,DOMAINS

def main():
    results={}
    for domain in ['math',*DOMAINS]:
        runs=[run_model(World(seed,noise=noise) if domain=='math' else PhysicalWorld(domain,seed,noise=noise),ReferenceTransport()) for seed in range(20) for noise in (0,.1)]
        results[domain]={'episodes':len(runs),'submitted':sum(r['status']=='submitted' for r in runs),'success':sum(bool(r['result'] and r['result']['success']) for r in runs)}
    with open('benchmarks/rc4.json','w') as f: json.dump(results,f,indent=2)
    print(json.dumps(results,indent=2))
if __name__=='__main__': main()
