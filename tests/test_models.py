import unittest,json,threading
from http.server import HTTPServer,BaseHTTPRequestHandler
from sde.models import *
class Models(unittest.TestCase):
    def test_math(self): self.assertTrue(run_model(World(1),ReferenceTransport())['result']['success'])
    def test_physical(self):
        for d in ('mechanics','thermodynamics','orbital','kinetics'): self.assertTrue(run_model(PhysicalWorld(d,1),ReferenceTransport())['result']['success'])
    def test_invalid(self):
        for raw in ['[]','{"experiment":true}','{"experiment":NaN}','{"experiment":1,"experiment":2}','{"submit":{"family":"linear","coefficients":[1]}}']:
            with self.assertRaises(ValueError): parse(raw,False)
    def test_retry(self):
        calls=[]
        def t(m):
            calls.append(m); return 'bad' if len(calls)==1 else ReferenceTransport()(m)
        self.assertEqual(run_model(World(1),t)['status'],'submitted')
        self.assertIsNotNone(json.loads(calls[1][-1]['content'])['previous_error'])
    def test_limit(self): self.assertEqual(len(run_model(World(1),lambda m:'bad')['trace']),3)
    def test_transport(self):
        def t(m): raise TimeoutError()
        self.assertEqual(run_model(World(1),t)['status'],'transport_error')
    def test_no_truth(self):
        def t(m):
            state=json.loads(m[-1]['content'])['state']; self.assertNotIn('seed',state); self.assertNotIn('_truth',state); self.assertNotIn('_points',state); return ReferenceTransport()(m)
        self.assertEqual(run_model(World(1),t)['status'],'submitted')
    def test_http(self):
        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                data=json.loads(self.rfile.read(int(self.headers['Content-Length']))); raw=ReferenceTransport()(data['messages']); out=json.dumps({'choices':[{'message':{'content':raw}}]}).encode(); self.send_response(200); self.end_headers(); self.wfile.write(out)
            def log_message(self,*a): pass
        with HTTPServer(('127.0.0.1',0),Handler) as server:
            thread=threading.Thread(target=server.serve_forever,daemon=True); thread.start()
            try: self.assertTrue(run_model(World(1),ChatEndpoint('http://127.0.0.1:%d'%server.server_port,'fixture'))['result']['success'])
            finally: server.shutdown(); thread.join()
