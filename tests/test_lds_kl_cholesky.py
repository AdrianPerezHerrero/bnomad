"""The LDS parameter KL factors numerically indefinite scales instead of failing."""
import unittest
import warnings

import torch

from hdpgpc.dynamics._distributions import _inverse_wishart_kl, _spd_cholesky


def matrix_with_spectrum(eigenvalues, seed=0):
    generator = torch.Generator().manual_seed(seed)
    d = len(eigenvalues)
    basis, _ = torch.linalg.qr(torch.randn(d, d, generator=generator, dtype=torch.float64))
    return basis @ torch.diag(torch.as_tensor(eigenvalues, dtype=torch.float64)) @ basis.T


class SpdCholeskyTests(unittest.TestCase):
    def test_positive_definite_factor_is_unchanged(self):
        matrix = matrix_with_spectrum([3., 2., 1., .5, 1e-3])
        matrix[0, 1] += 1e-14  # the symmetric part is factored, as before
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            factor = _spd_cholesky(matrix)
        expected = torch.linalg.cholesky(0.5 * (matrix + matrix.T))
        self.assertTrue(torch.equal(factor, expected))

    def test_numerically_indefinite_matrix_is_recovered_with_a_warning(self):
        matrix = matrix_with_spectrum([1., .3, 1e-2, 1e-6, -1e-12, -1e-11])
        with self.assertRaises(torch.linalg.LinAlgError):
            torch.linalg.cholesky(matrix)
        with self.assertWarnsRegex(RuntimeWarning, 'relative jitter'):
            factor = _spd_cholesky(matrix)
        self.assertTrue(torch.isfinite(factor).all())
        torch.testing.assert_close(factor @ factor.T, matrix, rtol=0., atol=1e-6)

    def test_non_finite_matrix_still_fails(self):
        matrix = torch.eye(3, dtype=torch.float64)
        matrix[1, 1] = float('nan')
        with self.assertRaises(torch.linalg.LinAlgError):
            _spd_cholesky(matrix)

    def test_inverse_wishart_kl_is_finite_for_an_indefinite_posterior_scale(self):
        prior = 1e-4 * torch.eye(6, dtype=torch.float64)
        posterior = matrix_with_spectrum([1., .3, 1e-2, 1e-6, -1e-12, -1e-11])
        with self.assertWarns(RuntimeWarning):
            value = _inverse_wishart_kl(20., posterior, 16., prior)
        self.assertTrue(torch.isfinite(value))


if __name__ == '__main__':
    unittest.main()
