import argparse,json,statistics
from .discovery import World,run_episode,export_jsonl
p=argparse.ArgumentParser(description='SDE reference benchmark'); p.add_argument('--episodes',type=int,default=100); p.add_argument('--seed',type=int,default=1000); p.add_argument('--noise',type=float,default=0); p.add_argument('--output'); a=p.parse_args()
if a.episodes<1: p.error('episodes must be positive')
r=[run_episode(World(a.seed+i,noise=a.noise)) for i in range(a.episodes)]
if a.output: export_jsonl(r,a.output)
print(json.dumps({'episodes':len(r),'seed_start':a.seed,'noise':a.noise,'success_rate':statistics.mean(x['result']['success'] for x in r),'family_accuracy':statistics.mean(x['result']['family_match'] for x in r),'mean_rmse':statistics.mean(x['result']['rmse'] for x in r),'mean_experiments':statistics.mean(x['result']['experiments'] for x in r)},indent=2))
