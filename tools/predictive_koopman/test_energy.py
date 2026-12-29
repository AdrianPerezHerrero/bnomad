"""Lightweight tests for the predictive representation pilot."""
import unittest
import study
import numpy as np
import torch
import energy
from hdpgpc.emissions import estimate_koopman_observation


class EnergyTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.y, self.z, self.x, self.ty, self.tx = energy.paired('white', 60, n=240)
        self.init = estimate_koopman_observation(self.y, np.arange(12)[:, None], components=3)

    def test_pairing(self):
        for case in ('clean','slow'):
            _, z, x, _, tx = energy.paired(case, 60, n=240)
            for a,b in [(z,self.z),(x,self.x),(tx,self.tx)]:
                np.testing.assert_array_equal(a,b)

    def test_whitening_and_dual(self):
        init, info = energy.initialize(self.y, self.init, (1,3,6))
        enc = np.linalg.pinv(init.basis).T[:, :3]
        z = (self.y-init.offset) @ enc
        np.testing.assert_allclose(np.cov(z.T), np.eye(3), atol=1e-10)
        np.testing.assert_allclose(enc.T @ init.C, np.eye(3), atol=1e-10)
        np.testing.assert_allclose(init.basis @ init.basis.T, self.init.basis @ self.init.basis.T,
                                   atol=1e-10)
        self.assertLessEqual(info['learned_energy'],info['pca_energy'])

    def test_rotation_symmetry(self):
        w = torch.tensor(self.y)
        q = torch.eye(12, dtype=w.dtype)[:, :3]
        a = torch.tensor([[.7,-.2,0],[.2,.7,0],[0,0,.8]], dtype=w.dtype)
        r = torch.linalg.qr(torch.tensor(np.random.default_rng(42).normal(size=(3,3)))).Q
        h = (1,3,6)
        torch.testing.assert_close(energy.energy(w,q,a,h),energy.energy(w,q@r,r.T@a@r,h))

    def test_no_wraparound_or_lookahead(self):
        w = torch.tensor([[1.],[2.],[4.],[8.]])
        self.assertEqual(float(energy.energy(w,torch.ones(1,1),torch.tensor([[2.]]),(1,3))),0.)
        with self.assertRaises(ValueError):
            energy.learn(w.numpy(),1,(4,))
        with self.assertRaises(ValueError):
            energy.learn(w.numpy(),1,(1,),far=1)

    def test_code_vs_loading(self):
        raw, _, proj = study.configuration(self.y,3,60,'shared-clock','recurrent','one-fixed')
        code, _, spec = study.configuration(self.y,3,60,'shared-clock','recurrent','one-code')
        self.assertIsNone(proj)
        self.assertTrue(raw.observation.koopman_freeze_rotation)
        self.assertTrue(code.observation.koopman_freeze_rotation)
        np.testing.assert_allclose(code.observation.koopman_basis, np.eye(3))
        enc = np.linalg.pinv(raw.observation.koopman_basis).T[:, :3]
        np.testing.assert_allclose(enc@enc.T,spec[1]@spec[1].T,atol=1e-7)


if __name__ == '__main__':
    unittest.main()
