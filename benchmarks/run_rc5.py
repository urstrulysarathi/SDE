import json
from sde.secure import evaluate,split_seeds,audit_overlap
from sde.models import ReferenceTransport

def main():
    results={}
    for domain in ('math','mechanics','thermodynamics','orbital','kinetics'):
        rows=[evaluate(ReferenceTransport(),domain,noise=.1,seed=s) for s in split_seeds(100,'test')]
        results[domain]={'episodes':len(rows),'submitted':sum(r['status']=='submitted' for r in rows),'success':sum(r.get('result',{}).get('success',False) for r in rows)}
    results['seed_overlap']=audit_overlap([split_seeds(100,k) for k in ('train','validation','test')])
    print(json.dumps(results,indent=2))
if __name__=='__main__': main()
