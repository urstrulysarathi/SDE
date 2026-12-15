"""Run from project root: python -m benchmarks.run_rc2"""
import json, statistics
from sde.discovery import World,run_episode,baseline
from sde.adaptive import adaptive

def main():
    out=[]
    for noise in (0,.1,.3):
        for agent in (baseline,adaptive):
            rs=[run_episode(World(i+1000,noise=noise),agent)['result'] for i in range(200)]
            out.append(dict(noise=noise,agent=agent.__name__,episodes=len(rs),success=sum(r['success'] for r in rs),family=sum(r['family_match'] for r in rs),mean_experiments=statistics.mean(r['experiments'] for r in rs),mean_rmse=statistics.mean(r['rmse'] for r in rs)))
    print(json.dumps(out,indent=2))
if __name__=='__main__': main()
