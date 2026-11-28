"""Dashboard state/security contracts; synthetic services are labeled test fixtures."""
import unittest
import pytest
from dashboard.controller import Controller, ControlError
from dashboard.catalog import Catalog


class InitialContracts(unittest.TestCase):
    def test_default_state_and_stale_control(self):
        with Controller(catalog=object(), factory=lambda c:None) as c:
            self.assertEqual(c.snapshot()['state'],'IDLE')
            with self.assertRaises(ControlError):c.command({'action':'stop','session_id':'stale'})

    @pytest.mark.requires_artifacts
    def test_catalog_rejects_unapproved_sources(self):
        c=Catalog()
        with self.assertRaises(ValueError):c.frames('bottle','../../etc')
        with self.assertRaises(ValueError):c.frames('../bottle','demo')


import concurrent.futures
import http.client
import json
import socket
import tempfile
import threading
import time
from pathlib import Path
from unittest.mock import patch
import numpy as np
# Load the real decoder before bounded fixture waits; cold dependency imports
# belong to module startup, not the synthetic event-gate timing contract.
from inspection.service import decode
from PIL import Image
from dashboard.server import LocalServer
from multicategory.state import digest


def wait(controller, predicate, timeout=5.):
    end=time.monotonic()+timeout
    with controller.cv:
        while time.monotonic()<end:
            s=controller.snapshot()
            if predicate(s):return s
            controller.cv.wait(.01)
    raise AssertionError('State wait failed: '+repr(controller.snapshot()))


class FixtureCatalog:
    """Small synthetic image source; never presented as actual model evidence."""
    def __init__(self, root, n=8):
        self.root=Path(root);self.path=self.root/'fixture.png'
        Image.fromarray(np.full((12,10,3),120,np.uint8)).save(self.path)
        self.n=n;self.categories={'bottle':{'available':True},'leather':{'available':True}}
    def frames(self, category, source):
        if category not in self.categories or source not in ['demo','test']:raise ValueError('Bad source')
        return [{'name':f'{category}/test/good/{i:03d}.png','sha256':digest(self.path)} for i in range(self.n)]
    def checked_path(self,row,category):return self.path


class FixtureService:
    def __init__(self, category, gate=None, fail=False):
        self.identity={'category':category,'checkpoint_sha256':'1'*64,'thresholds':{'image':2.,'pixel':3.},'calibration_n':41,'manifest_sha256':'2'*64}
        self.closed=False;self.calls=0;self.gate=gate;self.fail=fail;self.predict_threads=set()
    def predict(self,rgb):
        self.calls+=1;self.predict_threads.add(threading.get_ident())
        if self.gate:self.gate.wait(3.)
        if self.fail:raise RuntimeError('CUDA OOM fixture')
        return {'score':1.,'decision':'NORMAL','anomaly_map':np.ones((256,256),np.float32),'mask':np.zeros((256,256),bool),
                'timing':{'preprocessing_ms':0.,'h2d_ms':0.,'model_ms':0.,'postprocessing_ms':0.,'processing_ms':0.},
                'memory':{'allocated_bytes':1,'reserved_bytes':2,'peak_allocated_bytes':3,'peak_reserved_bytes':4}}
    def close(self):self.closed=True;return {'ok':True,'model_released':True}


class ControllerTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.catalog=FixtureCatalog(self.temp.name);self.services=[]
    def tearDown(self):self.temp.cleanup()
    def factory(self,category):
        s=FixtureService(category);self.services.append(s);return s
    def start(self,c,**kwargs):
        return c.command({'action':'start','session_id':c.sid,'category':'bottle','source':'demo','paused':True,**kwargs})
    def command(self,c,action,**kwargs):return c.command({'action':action,'session_id':c.sid,**kwargs})

    def test_paused_step_and_resume(self):
        with Controller(self.catalog,self.factory,warmup=2) as c:
            self.start(c);wait(c,lambda s:s['state']=='PAUSED')
            self.command(c,'step');wait(c,lambda s:s['frames']==1 and not s['in_flight'])
            time.sleep(.05);self.assertEqual(c.snapshot()['frames'],1)
            self.assertEqual(c.snapshot()['warmup_calls'],0)
            self.command(c,'resume');wait(c,lambda s:s['state']=='STOPPED')
            self.assertEqual(c.snapshot()['frames'],8);self.assertEqual(c.snapshot()['warmup_calls'],2)
            self.assertTrue(self.services[0].closed)
            self.assertEqual(self.services[0].predict_threads,{c.thread.ident})

    def test_stop_waits_for_inflight_and_rejects_restart(self):
        gate=threading.Event();service=FixtureService('bottle',gate)
        with Controller(self.catalog,lambda _:service,warmup=0) as c:
            self.start(c,paused=False);wait(c,lambda s:s['in_flight'])
            self.command(c,'stop');self.assertEqual(c.snapshot()['state'],'STOPPING')
            with self.assertRaises(ControlError):self.start(c,category='leather',source='test')
            gate.set();wait(c,lambda s:s['state']=='STOPPED')
            self.assertEqual(c.snapshot()['frames'],0);self.assertTrue(service.closed)

    def test_pause_allows_inflight_finish_only(self):
        gate=threading.Event();service=FixtureService('bottle',gate)
        with Controller(self.catalog,lambda _:service,warmup=0) as c:
            self.start(c,paused=False);wait(c,lambda s:s['in_flight'])
            self.command(c,'pause');gate.set();wait(c,lambda s:s['frames']==1 and not s['in_flight'])
            time.sleep(.05);self.assertEqual(c.snapshot()['frames'],1);self.assertEqual(c.snapshot()['state'],'PAUSED')

    def test_switch_resets_identity_assets_and_rejects_stale(self):
        with Controller(self.catalog,self.factory,warmup=0) as c:
            old=self.start(c)['session_id'];wait(c,lambda s:s['state']=='PAUSED')
            self.command(c,'step');wait(c,lambda s:s['frames']==1)
            self.command(c,'stop');wait(c,lambda s:s['state']=='STOPPED')
            self.start(c,category='leather',source='test');wait(c,lambda s:s['state']=='PAUSED')
            self.assertIsNone(c.snapshot()['latest']);self.assertEqual(c.snapshot()['identity']['category'],'leather')
            with self.assertRaises(ControlError):c.asset(old,1,'map.npy')
            with self.assertRaises(ControlError):c.command({'action':'stop','session_id':old})
            self.assertTrue(self.services[0].closed)

    def test_error_and_cleanup(self):
        service=FixtureService('bottle',fail=True)
        with Controller(self.catalog,lambda _:service,warmup=0) as c:
            self.start(c,paused=False);wait(c,lambda s:s['state']=='ERROR' and s['can_start'])
            self.assertIn('CUDA OOM',c.snapshot()['error']);self.assertTrue(service.closed)
            self.assertEqual(c.snapshot()['frames'],0)

    def test_disconnect_lease_and_refresh(self):
        with Controller(self.catalog,self.factory,warmup=0,lease=.15) as c:
            self.start(c);wait(c,lambda s:s['state']=='PAUSED')
            for _ in range(3):time.sleep(.05);c.touch()
            self.assertEqual(c.snapshot()['state'],'PAUSED')
            wait(c,lambda s:s['state']=='STOPPED')
            self.assertIn('lease',c.snapshot()['reason'])

    def test_bounds_and_one_pending_step(self):
        gate=threading.Event();service=FixtureService('bottle',gate)
        with Controller(self.catalog,lambda _:service,warmup=0) as c:
            self.start(c);wait(c,lambda s:s['state']=='PAUSED')
            self.command(c,'step');wait(c,lambda s:s['in_flight'])
            with self.assertRaises(ControlError):self.command(c,'step')
            gate.set();wait(c,lambda s:s['frames']==1)
            self.command(c,'resume');wait(c,lambda s:s['state']=='STOPPED')
            self.assertEqual(len(c.cache),3);self.assertLessEqual(len(c.history),60)
            self.assertEqual(len(self.services),0) # Factory was explicit single service.

    def test_concurrent_start_only_one_service_and_worker(self):
        with Controller(self.catalog,self.factory,warmup=0) as c:
            data={'action':'start','session_id':None,'category':'bottle','source':'demo','paused':True}
            def start():
                try:c.command(data);return True
                except ControlError:return False
            with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
                results=list(pool.map(lambda _:start(),range(8)))
            self.assertEqual(sum(results),1);wait(c,lambda s:s['state']=='PAUSED')
            self.assertEqual(len(self.services),1)
            self.assertTrue(c.thread.is_alive())
        self.assertFalse(c.thread.is_alive())

    def test_live_fps_change_updates_waiting_deadline(self):
        with Controller(self.catalog,self.factory,warmup=0) as c:
            self.start(c,paused=False,fps=.1);wait(c,lambda s:s['frames']==1)
            self.command(c,'rate',fps=30)
            wait(c,lambda s:s['frames']>=2,timeout=1.)

    def test_mismatched_service_identity_and_cleanup_failure(self):
        service=FixtureService('leather')
        with Controller(self.catalog,lambda _:service,warmup=0) as c:
            self.start(c);wait(c,lambda s:s['state']=='ERROR' and s['can_start'])
            self.assertIn('identity mismatch',c.snapshot()['error']);self.assertTrue(service.closed)
        service=FixtureService('bottle')
        service.close=lambda:{'ok':False,'error':'fixture context lost'}
        with Controller(self.catalog,lambda _:service,warmup=0) as c:
            self.start(c);wait(c,lambda s:s['state']=='PAUSED');self.command(c,'stop')
            wait(c,lambda s:s['state']=='ERROR' and s['can_start'])
            self.assertIn('Cleanup failed',c.snapshot()['error'])

    def test_invalid_fps_schema_and_model_failure(self):
        with Controller(self.catalog,self.factory) as c:
            for fps in [float('nan'),float('inf'),True,'10',0,31]:
                with self.assertRaises(ControlError):self.start(c,fps=fps)
            with self.assertRaises(ControlError):c.command({'action':'start','session_id':None,'path':'/etc/passwd'})
        def fail(_):raise RuntimeError('Checkpoint mismatch fixture')
        with Controller(self.catalog,fail) as c:
            self.start(c);wait(c,lambda s:s['state']=='ERROR' and s['can_start'])
            self.assertIn('Checkpoint mismatch',c.snapshot()['error'])


class BoundaryTests(unittest.TestCase):
    def test_allowed_path_traversal_symlinks_and_changed_bytes(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);c=Catalog.__new__(Catalog);c.root=root
            p=root/'bottle/test/good/000.png';p.parent.mkdir(parents=True);p.write_bytes(b'fixture')
            row={'name':'bottle/test/good/000.png','sha256':digest(p)}
            self.assertEqual(c.checked_path(row,'bottle'),p)
            for name in ['../etc/passwd','/etc/passwd','bottle/test/../000.png','leather/test/good/000.png']:
                with self.assertRaises(ValueError):c.checked_path({'name':name,'sha256':'1'*64},'bottle')
            p.write_bytes(b'changed')
            with self.assertRaises(ValueError):c.checked_path(row,'bottle')
            link=root/'bottle/test/good/link.png';link.symlink_to('/etc/passwd')
            with self.assertRaises(ValueError):c.checked_path({'name':'bottle/test/good/link.png','sha256':'1'*64},'bottle')

    @pytest.mark.historical
    def test_prior_artifact_preservation(self):
        m=json.loads(Path('outputs/task010/preservation.json').read_text())
        # Task011 intentionally versions two presentation/test paths pinned by
        # the historical Task010 inventory. Validate exact archived-before and
        # approved-after bytes; every other historical identity remains strict.
        transitions=json.loads(Path('docs/evidence/TASK_011/source-transitions.json').read_text())['changes']
        allowed={'inspection/display.py','tests/test_inspection.py'}
        for name,h in m['sha256'].items():
            if name in allowed:
                r=transitions[name]
                self.assertEqual(r['before_sha256'],h)
                self.assertEqual(digest(r['archive']),h)
                self.assertEqual(digest(name),r['after_sha256'])
            else:self.assertEqual(digest(name),h,name)


class HTTPTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.catalog=FixtureCatalog(self.temp.name)
        self.c=Controller(self.catalog,lambda cat:FixtureService(cat),warmup=0)
        self.server=LocalServer(self.c,self.catalog.categories,0)
        self.thread=threading.Thread(target=self.server.serve_forever,kwargs={'poll_interval':.01});self.thread.start()
        self.port=self.server.server_port
    def tearDown(self):
        self.server.shutdown();self.c.close();self.server.server_close();self.thread.join();self.temp.cleanup()
    def request(self,path,method='GET',body=None,headers=None):
        h={'Host':f'127.0.0.1:{self.port}',**(headers or {})}
        conn=http.client.HTTPConnection('127.0.0.1',self.port,timeout=5)
        try:
            conn.request(method,path,body=body,headers=h);r=conn.getresponse();return r.status,dict(r.headers),r.read()
        finally:conn.close()
    def post(self,data,headers=None):
        return self.request('/api/control','POST',json.dumps(data),{'Origin':f'http://127.0.0.1:{self.port}','X-Session-Token':self.server.token,'Content-Type':'application/json',**(headers or {})})
    def test_routes_methods_local_binding_and_headers(self):
        self.assertEqual(self.server.server_address[0],'127.0.0.1')
        for path in ['/','/style.css','/app.js','/api/bootstrap','/api/status']:
            status,h,body=self.request(path);self.assertEqual(status,200);self.assertIn('Content-Security-Policy',h);self.assertTrue(body)
        self.assertEqual(self.request('/missing')[0],404)
        self.assertEqual(self.request('/api/control')[0],405)
        for method in ['PUT','DELETE','PATCH','OPTIONS','TRACE','HEAD']:
            self.assertEqual(self.request('/api/status',method)[0],405)
        self.assertEqual(self.request('/api/status','POST',b'')[0],405)
    def test_host_origin_csrf_and_cross_site(self):
        data={'action':'start','session_id':None,'category':'bottle','source':'demo','paused':True}
        for headers in [{'Host':'evil.example'},{'Origin':'http://evil.example'},{'X-Session-Token':'wrong'},{'Sec-Fetch-Site':'cross-site'}]:
            self.assertEqual(self.post(data,headers)[0],403)
        self.assertEqual(self.request('/api/bootstrap',headers={'Origin':'null'})[0],403)
        self.assertEqual(self.request('/api/status',headers={'Host':'localhost.evil:8765'})[0],403)
        self.assertEqual(self.post(data)[0],200)
    def test_malformed_bodies_paths_and_budgets(self):
        for path in ['/../etc/passwd','/%2e%2e/etc/passwd','/api/status?path=/etc','/api/status\\bad','/'+'x'*600]:
            self.assertEqual(self.request(path)[0],400)
        h={'Origin':f'http://127.0.0.1:{self.port}','X-Session-Token':self.server.token,'Content-Type':'application/json'}
        self.assertEqual(self.request('/api/control','POST','{',h)[0],400)
        self.assertEqual(self.request('/api/control','POST','{"fps":NaN}',h)[0],400)
        self.assertEqual(self.request('/api/control','POST','x'*4097,h)[0],413)
        self.assertEqual(self.request('/api/control','POST','{}',{**h,'Content-Type':'text/plain'})[0],415)
        self.assertEqual(self.request('/api/status',headers={'Long':'x'*1500})[0],431)
    def test_refresh_preserves_session_and_assets_are_tied_to_it(self):
        self.post({'action':'start','session_id':None,'category':'bottle','source':'demo','paused':True})
        s=wait(self.c,lambda s:s['state']=='PAUSED')
        self.post({'action':'step','session_id':s['session_id']});s=wait(self.c,lambda s:s['frames']==1)
        refreshed=json.loads(self.request('/api/status')[2]);self.assertEqual(refreshed['session_id'],s['session_id'])
        self.assertEqual(self.request(f"/api/frame/{s['session_id']}/1/map.npy")[0],200)
        self.assertEqual(self.request('/api/frame/'+'f'*32+'/1/map.npy')[0],409)
        self.assertEqual(self.request(f"/api/frame/{s['session_id']}/999/map.npy")[0],410)
    def test_slow_connection_budget_rejects_excess(self):
        clients=[]
        try:
            for _ in range(8):
                sock=socket.create_connection(('127.0.0.1',self.port),timeout=2)
                sock.sendall(b'GET /api/status HTTP/1.0\r\n');clients.append(sock)
            deadline=time.monotonic()+2
            while self.server.slots._value and time.monotonic()<deadline:time.sleep(.01)
            self.assertEqual(self.server.slots._value,0)
            self.assertEqual(self.request('/api/status')[0],503)
        finally:
            for sock in clients:sock.close()

    def test_http_parallel_snapshot_reads(self):
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
            statuses=list(pool.map(lambda _:self.request('/api/status')[0],range(12)))
        self.assertEqual(statuses,[200]*12)
    def test_port_in_use_clear_error_and_shutdown_releases_port(self):
        with self.assertRaises(OSError):LocalServer(self.c,self.catalog.categories,self.port)
        self.assertTrue(self.thread.is_alive())
        self.server.shutdown();self.server.server_close();self.thread.join()
        reopened=LocalServer(self.c,self.catalog.categories,self.port)
        reopened.server_close();self.assertFalse(self.thread.is_alive())




class LeaseTests(unittest.TestCase):
    def test_local_lease_is_exclusive_and_reusable(self):
        from dashboard.lease import BackendLease
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'backend.lock';first=BackendLease(path).acquire();other=BackendLease(path)
            try:
                with self.assertRaisesRegex(RuntimeError,'Another Task 010'):other.acquire()
            finally:first.close()
            other.acquire();other.close();self.assertTrue(path.exists())

    def test_cross_process_lease_and_owner_exit_release(self):
        from dashboard.lease import BackendLease
        import subprocess,sys
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'backend.lock';lease=BackendLease(path).acquire()
            script='from dashboard.lease import BackendLease; lease=BackendLease('+repr(str(path))+').acquire()'
            try:
                blocked=subprocess.run([sys.executable,'-B','-c',script],capture_output=True,text=True)
                self.assertNotEqual(blocked.returncode,0);self.assertIn('Another Task 010',blocked.stderr)
            finally:lease.close()
            released=subprocess.run([sys.executable,'-B','-c',script],capture_output=True,text=True)
            self.assertEqual(released.returncode,0)
            again=BackendLease(path).acquire();again.close()

if __name__=='__main__':unittest.main()
