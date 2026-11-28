"""Faithful full-mask rendering: geometry contracts, not better-looking predictions."""
import unittest
import pytest
import numpy as np
from inspection.localization import views,inside_boundary


class LocalizationTests(unittest.TestCase):
    def test_exact_support_and_strict_threshold(self):
        rgb=np.full((256,256,3),100,np.uint8);a=np.zeros((256,256),np.float32)
        a[20:80,30:100]=3.;a[25:30,40:45]=0.;a[200,200]=3.;a[0,0]=2.
        mask=a>2.;v=views(rgb,a,2.,mask)
        np.testing.assert_array_equal(v['mask'],mask)
        np.testing.assert_array_equal(v['binary'],np.repeat((mask*255).astype(np.uint8)[...,None],3,axis=2))
        np.testing.assert_array_equal(v['overlay'][~mask],v['original'][~mask])
        self.assertFalse(v['mask'][0,0]);self.assertFalse(v['mask'][27,42])
        self.assertTrue(v['boundary'][200,200]);self.assertFalse(np.any(v['boundary']&~mask))
        interior=mask&~v['boundary']
        expected=(v['original'][interior]*.75+np.array([0,0,255])*.25).astype(np.uint8)
        np.testing.assert_array_equal(v['overlay'][interior],expected)
        np.testing.assert_array_equal(v['overlay'][v['boundary']],np.tile([0,0,255],(v['boundary'].sum(),1)))

    def test_reject_map_mask_mismatch(self):
        with self.assertRaisesRegex(ValueError,'mask'):
            views(np.zeros((256,256,3),np.uint8),np.zeros((256,256),np.float32),1.,np.ones((256,256),bool))

    def test_empty_full_and_border_masks(self):
        for fill in [False,True]:
            a=np.full((256,256),2. if fill else 0.,np.float32);mask=a>1
            v=views(np.zeros((256,256,3),np.uint8),a,1.,mask)
            self.assertEqual(int(v['mask'].sum()),65536 if fill else 0)
            self.assertEqual(int(v['boundary'].sum()),1020 if fill else 0)
        m=np.zeros((256,256),bool);m[:,0]=True;m[80:85,180:185]=True
        b=inside_boundary(m);self.assertTrue(b[:,0].all());self.assertFalse(np.any(b&~m))

    def test_invalid_maps_masks_and_inputs(self):
        rgb=np.zeros((256,256,3),np.uint8);a=np.zeros((256,256),np.float32);m=a>1
        for bad in [np.full((256,256),np.nan),np.zeros((32,32))]:
            with self.assertRaises(ValueError):views(rgb,bad,1.,m)
        for t in [float('nan'),float('inf'),0,-1]:
            with self.assertRaises(ValueError):views(rgb,a,t,m)
        with self.assertRaises(ValueError):views(rgb,a,1.,m.astype(np.uint8))



class SavedEvidenceTests(unittest.TestCase):
    @pytest.mark.historical
    def test_bottle_leather_maps_keep_all_support_and_heat_pixels(self):
        import cv2
        from docs.evidence.TASK_011.diagnose import cases
        for case in cases():
            t=case['identity']['thresholds']['pixel'];v=views(case['rgb'],case['map'],t,case['mask'])
            np.testing.assert_array_equal(v['original'],case['original'])
            old_heat=cv2.imread(str(case['folder']/'heatmap.png'))
            np.testing.assert_array_equal(v['heatmap'],old_heat)
            np.testing.assert_array_equal(v['mask'],case['mask'])
            np.testing.assert_array_equal(v['overlay'][~case['mask']],case['original'][~case['mask']])
            self.assertEqual(int((v['binary'][...,0]>0).sum()),case['row']['localized_pixels'])

    def test_dashboard_raw_payload_preserves_map(self):
        import io
        from PIL import Image
        from dashboard.render import encode_frame
        from inspection.service import output_values
        a=np.zeros((256,256),np.float32);a[10:60,20:80]=4
        r=output_values(2.,a,{'image':3.,'pixel':3.});r['timing']={'processing_ms':1}
        identity={'category':'bottle','checkpoint_sha256':'a'*64,'thresholds':{'image':3.,'pixel':3.}}
        assets=encode_frame(np.zeros((256,256,3),np.uint8),r,identity,1,'fixture')
        np.testing.assert_array_equal(np.load(io.BytesIO(assets['map.npy']),allow_pickle=False),a)
        raw=np.asarray(Image.open(io.BytesIO(assets['mask.png'])))
        np.testing.assert_array_equal(raw[...,0]>0,a>3.)
        self.assertEqual(set(np.unique(raw)),{0,255})

    @pytest.mark.historical
    def test_exact_authorized_source_transitions(self):
        import json
        from pathlib import Path
        from multicategory.state import digest
        expected={'inspection/display.py','dashboard/render.py','dashboard/server.py','dashboard/static/index.html','dashboard/static/style.css','dashboard/static/app.js','tests/test_inspection.py','tests/test_dashboard.py'}
        t=json.loads(Path('docs/evidence/TASK_011/source-transitions.json').read_text())['changes']
        self.assertEqual(set(t),expected)
        for name,r in t.items():
            self.assertEqual(digest(r['archive']),r['before_sha256'])
            self.assertEqual(digest(name),r['after_sha256'])


class MaskHTTPTests(unittest.TestCase):
    from tests.test_dashboard import HTTPTests as _Fixture
    setUp=_Fixture.setUp
    tearDown=_Fixture.tearDown
    request=_Fixture.request
    post=_Fixture.post

    def test_lossless_mask_endpoint_and_state_controls(self):
        import io,json
        from PIL import Image
        from tests.test_dashboard import FixtureService,wait
        def factory(category):
            s=FixtureService(category);predict=s.predict
            def output(rgb):
                r=predict(rgb);r['anomaly_map'][31:61,44:64]=4.;r['anomaly_map'][32,45]=3.
                r['mask']=r['anomaly_map']>s.identity['thresholds']['pixel'];return r
            s.predict=output;return s
        self.c.factory=factory
        self.post({'action':'start','session_id':None,'category':'bottle','source':'demo','paused':True})
        state=wait(self.c,lambda s:s['state']=='PAUSED');sid=state['session_id']
        self.post({'action':'step','session_id':sid});state=wait(self.c,lambda s:s['frames']==1 and not s['in_flight'])
        status,headers,data=self.request(f'/api/frame/{sid}/1/mask.png')
        self.assertEqual(status,200);self.assertEqual(headers['Content-Type'],'image/png')
        pixels=np.asarray(Image.open(io.BytesIO(data)))[...,0]
        amap=np.load(io.BytesIO(self.request(f'/api/frame/{sid}/1/map.npy')[2]),allow_pickle=False)
        np.testing.assert_array_equal(pixels>0,amap>3.)
        self.assertEqual(int((pixels>0).sum()),599)
        self.assertEqual(state['latest']['localized_pixels'],599)
        self.assertEqual(self.post({'action':'resume','session_id':sid})[0],200)
        self.assertEqual(self.post({'action':'pause','session_id':sid})[0],200)
        self.assertEqual(self.post({'action':'stop','session_id':sid})[0],200)
        wait(self.c,lambda s:s['state']=='STOPPED')

if __name__=='__main__':unittest.main()
