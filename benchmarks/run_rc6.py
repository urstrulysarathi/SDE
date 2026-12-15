"""Matched-world ablation and exact mathematical law contamination audit."""
import json, statistics, random
from sde.discovery import World, baseline, run_episode
from sde.adaptive import adaptive, assess
from sde.secure import split_seeds

def fixed_assessment(state):
    if state['remaining']:
        return baseline(state)
    return {'submit':assess(state)[0]['hypothesis']}

def adaptive_full(state):
    if state['remaining'] and state['noise']==0:
        # Disable early stopping without changing assessment noise floor.
        action=adaptive(state)
        if 'submit' in action:
            return {'experiment':max((i/16 for i in range(-32,33)),key=lambda x:min(abs(x-a) for a,b in state['observations']))}
        return action
    return adaptive(state)

def fingerprint(world):
    h=world._truth # trusted offline audit only
    return (h.family,tuple(h.coefficients))

def audit(count=1000):
    groups={k:[fingerprint(World(s)) for s in split_seeds(count,k)] for k in ('train','validation','test')}
    return {'count_per_split':count,'unique':{k:len(set(v)) for k,v in groups.items()},'shared_train_test_laws':len(set(groups['train']) & set(groups['test'])),'test_episodes_seen_in_train':sum(x in set(groups['train']) for x in groups['test'])}

def main():
    rows=[]
    for noise in (0,.1,.3):
        for agent in (baseline,fixed_assessment,adaptive_full,adaptive):
            results=[run_episode(World(f'rc6:comparison:{i}',noise=noise),agent)['result'] for i in range(300)]
            rows.append(dict(noise=noise,agent=agent.__name__,episodes=len(results),success=sum(r['success'] for r in results),family=sum(r['family_match'] for r in results),mean_rmse=statistics.mean(r['rmse'] for r in results),mean_experiments=statistics.mean(r['experiments'] for r in results)))
    print(json.dumps({'comparison':rows,'contamination':audit()},indent=2))
if __name__=='__main__': main()
