import unittest, json, subprocess, sys
from sde import __version__
from sde.models import ChatEndpoint, ReferenceTransport
from sde.secure import evaluate
from sde.splits import disjoint_splits, law_key
class ReleaseTests(unittest.TestCase):
    def test_version(self): self.assertEqual(__version__, '1.0.0')
    def test_cli_hardened(self):
        r=json.loads(subprocess.check_output([sys.executable,'-m','sde.model_cli','--reference','--domain','orbital']))
        self.assertEqual(r['status'],'submitted'); self.assertIsNone(r['seed'])
    def test_remote_http(self):
        with self.assertRaises(ValueError): ChatEndpoint('http://example.com','fixture','secret')
    def test_feedback(self):
        calls=[]
        def transport(m):
            calls.append(json.loads(m[-1]['content']))
            return '{}' if len(calls)==1 else ReferenceTransport()(m)
        self.assertEqual(evaluate(transport,seed=1)['status'],'submitted')
        self.assertIsNotNone(calls[1]['previous_error'])
    def test_full_split(self):
        keys=[law_key(s) for group in disjoint_splits(300).values() for s in group]
        self.assertEqual(len(keys),900); self.assertEqual(len(set(keys)),900)
