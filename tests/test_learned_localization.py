"""Focused scientific and architecture contracts for Task 017."""
import unittest
import pytest
import numpy as np
import torch

from learned_localization.model import CHANNELS, INPUTS, Decoder, segmentation_loss
from learned_localization.protocol import AUX_VALIDATION, CATEGORIES, ROOT
from learned_localization.train import cut_from_rows, cuts_per_frame, decision_stats
from inspection.registry import read


class LearnedLocalizationTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)

    def test_decoder_modes_and_geometry(self):
        for mode,parts in INPUTS.items():
            channels=sum(CHANNELS[p] for p in parts)
            model=Decoder(mode).eval()
            y=model(torch.zeros(2,channels,32,48))
            self.assertEqual(y.shape,(2,1,32,48))
            self.assertTrue(torch.isfinite(y).all())

    def test_residual_decoder_can_activate_a_low_patch_score(self):
        model=Decoder('residual').eval()
        with torch.no_grad():
            for p in model.parameters():p.zero_()
            model.out.bias.fill_(4.)
            y=model(torch.zeros(1,20,32,32))
        self.assertTrue((y>0).all())

    def test_losses_backward_and_clean_negatives(self):
        for loss in ('dice','focal','tversky'):
            for positive in (False,True):
                x=torch.zeros(1,1,8,8,requires_grad=True)
                y=torch.zeros_like(x)
                if positive:y[0,0,0,0]=1
                z=segmentation_loss(x,y,loss)
                self.assertTrue(torch.isfinite(z))
                z.backward()
                self.assertTrue(torch.isfinite(x.grad).all())
                self.assertGreater(float(x.grad[0,0,3,3]),0)
                if positive:self.assertLess(float(x.grad[0,0,0,0]),0)

    def test_two_level_normal_cut_and_strict_confusion(self):
        a=np.arange(1024,dtype=np.float32)
        q=cuts_per_frame(a)
        self.assertLess(q['tail98'],q['max'])
        self.assertEqual(cut_from_rows([q,cuts_per_frame(2*a)],'max'),2046)
        decision=decision_stats(3,2,1,4)
        self.assertEqual(decision['recall'],.75)
        self.assertEqual(decision['iou'],.5)

    @pytest.mark.historical
    def test_frozen_source_and_category_separation(self):
        plan=read(ROOT/'protocol.json')['tracks']
        self.assertEqual(set(plan['A']),set(CATEGORIES))
        self.assertEqual(len(plan['B']),11)
        self.assertEqual(set(AUX_VALIDATION),{c for c,s in plan['B'].items() if s['scope']=='val'})
        self.assertFalse(set(plan['A'])&set(plan['B']))
        for d in plan['A'].values():
            split=d['development']
            self.assertEqual(set(d['full_fit']),set().union(*(set(x) for x in split.values())))
            self.assertEqual(sum(map(len,split.values())),len(set(d['full_fit'])))
            self.assertFalse(set(d['full_fit'])&set(d['calibration']+d['test']))
        for b in plan['B'].values():
            self.assertFalse(set(b['examples'])&set(b['bank']+b['devcal']))


if __name__=='__main__':
    unittest.main()
