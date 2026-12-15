import unittest,json
from sde.secure import Session,evaluate,split_seeds,audit_overlap
from sde.models import ReferenceTransport
class SecurityTests(unittest.TestCase):
    def test_attacks(self):
        for raw in ['{"experiment":NaN}','{"experiment":true}','{"experiment":0,"experiment":1}','{"experiment":0,"submit":0}','{"experiment":1e999}','{"experiment":3}','{"reward":1}','{"submit":{"family":"linear","coefficients":[0,1e99]}}','['*2000+']'*2000,' '*16001]:
            s=Session(seed=1); self.assertEqual(s.step(raw)['status'],'invalid'); self.assertEqual(s.state()['remaining'],12)
    def test_lockout(self):
        s=Session(seed=1)
        for _ in range(3): r=s.step('{}')
        self.assertEqual(r['status'],'closed'); self.assertEqual(s.step('{"experiment":0}')['status'],'closed')
    def test_terminal(self):
        s=Session(seed=1); self.assertEqual(s.step('{"submit":{"family":"linear","coefficients":[0,0]}}')['status'],'submitted'); self.assertEqual(s.step('{"experiment":0}')['status'],'closed')
    def test_budget(self):
        s=Session(budget=1,seed=1); s.step('{"experiment":0}'); self.assertEqual(s.step('{"experiment":1}')['status'],'invalid')
    def test_state_copy(self):
        s=Session(seed=1); a=s.state(); a['remaining']=999; self.assertEqual(s.state()['remaining'],12)
    def test_public_fields(self):
        s=Session(seed=1); self.assertEqual(set(s.state()),{'domain','families','remaining','noise','observations'})
    def test_splits(self):
        a,b,c=[split_seeds(100,k) for k in ('train','validation','test')]; self.assertEqual(audit_overlap([a,b,c]),[]); self.assertEqual(audit_overlap([a,a]),sorted(a))
    def test_reference(self):
        for domain in ('math','mechanics','thermodynamics','orbital','kinetics'):
            self.assertEqual(evaluate(ReferenceTransport(),domain,seed=1)['status'],'submitted')
