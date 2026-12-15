import json, statistics
from sde.physical import DOMAINS, PhysicalWorld, run_physical
from sde.discovery import export_jsonl

def main():
    records=[]; summary=[]
    for d in DOMAINS:
        for noise in (0.,.05,.1):
            rows=[run_physical(PhysicalWorld(d,s,noise=noise)) for s in range(100)]; records.extend(rows)
            r=[x['result'] for x in rows]; summary.append(dict(domain=d,noise=noise,episodes=len(r),successes=sum(x['success'] for x in r),mean_relative_rmse=statistics.mean(x['relative_rmse'] for x in r),mean_experiments=statistics.mean(x['experiments'] for x in r)))
    with open('benchmarks/rc3.json','w') as f: json.dump(summary,f,indent=2)
    export_jsonl(records,'benchmarks/physical_experiences.jsonl'); print(json.dumps(summary,indent=2))
if __name__=='__main__': main()
