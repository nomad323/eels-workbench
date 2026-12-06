"""Independent elastic drift/distractor, cap and weak-q controls."""
import unittest

import numpy as np
from workbench import spectral_registration as reg
from workbench.kernels.npy_io import AxisCoord
from workbench.packet import DataPacket


def packet(a, center):
    return DataPacket('fixture', axes=['q','E'] if a.ndim==2 else ['E'], data=a,
                      coords={'E':AxisCoord(.01,-center*.01,'eV')})


class ElasticBandTests(unittest.TestCase):
    def test_large_signed_cap_and_unrelated_stronger_loss_with_different_motion(self):
        e = np.arange(1028)
        # Asymmetric elastic doublet; a narrow loss feature moves independently.
        for center, k in [(108,500),(806,-500),(108,501),(806,-501)]:
            with self.subTest(center=center,k=k):
                loss = 850 if k>0 else 150
                def elastic(j):
                    return np.exp(-.5*((e-j)/3.1)**2)+.7*np.exp(-.5*((e-j-9)/2.3)**2)
                r = elastic(center)+4*np.exp(-.5*((e-loss)/1.2)**2)
                m = 1.7*elastic(center+k)+8*np.exp(-.5*((e-loss+11)/1.8)**2)
                cfg = reg.settings(packet(r,center), {})
                ref = reg.reference(r,cfg)
                lo,hi = next((lo,lo+len(trace)) for lo,trace,*_ in ref.groups.values())
                self.assertTrue(lo <= center < hi and not lo <= loss < hi)
                _,d,_,_ = reg.match(ref,m,cfg)
                if abs(k)>500:
                    self.assertTrue(np.isnan(d))
                else:
                    self.assertEqual(float(d), k)
                    # Masked scoring must NOT zero a real inelastic output.
                    out=reg.apply(m,None,d)
                    measured=loss-11-k
                    if 0<=measured<len(e):
                        self.assertEqual(out[measured],m[loss-11])

    def test_weak_rows_share_only_a_supported_position_shift_not_zeros_or_gap_fill(self):
        e=np.arange(128); n=12
        base=np.exp(-.5*((e-60)/4.)**2)
        r=np.zeros((n,len(e))); m=r.copy()
        r[:4]=base; m[:4,7:]=r[:4,:-7]
        m[-1]=np.nan; m[7,51:83]=np.nan
        r[4:7,110]=13.; m[4:7,117]=13.  # full output still contains non-ZLP signal
        p=packet(r,60)
        def run(**params):
            cfg=reg.settings(p,{'q_max_shift_ch':0,**params}); return reg.match(reg.reference(r,cfg),m,cfg)
        _,d,_,shared=run(); self.assertEqual(shared,6)
        np.testing.assert_allclose(d,[7]*7+[np.nan]+[7]*3+[np.nan]); out=reg.apply(m,None,d)
        self.assertEqual(out[4,110],13.); self.assertTrue(np.isnan(out[-1]).all())
        _,d,_,shared=run(zlp_weak_fraction=0); self.assertEqual(shared,0)
        self.assertTrue(np.isnan(d[4:]).all())

    def test_historical_unlimited_is_bounded_and_invalid_explicit_limit_rejected(self):
        p=packet(np.zeros(1028),500)
        self.assertEqual(reg.settings(p,{'zlp_max_shift_ch':-1})['ncc']['limit'],500)
        with self.assertRaisesRegex(ValueError,'500'):
            reg.settings(p,{'zlp_max_shift_ch':501})

    def test_flat_noise_and_ambiguous_repeated_template_are_not_zlps(self):
        rng=np.random.default_rng(491)
        a=rng.normal(size=1028); cfg=reg.settings(packet(a,200),{})
        self.assertFalse(reg.reference(a,cfg).groups)
        e=np.arange(1028); base=np.maximum(0,1-abs(e-200)/7.)**2
        ref=reg.reference(base,cfg)
        for m in (np.zeros_like(e,dtype=float), np.roll(base,30)+np.roll(base,115)):
            self.assertTrue(np.isnan(reg.match(ref,m,cfg)[1]))
