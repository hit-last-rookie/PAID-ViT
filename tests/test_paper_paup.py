import unittest

import torch

from models.paper_paup import PaperPAUP, precision_bias


class PaperPAUPTest(unittest.TestCase):
    def test_bias_value_and_gradient(self):
        scores = torch.tensor([[0.1, 0.22, -0.12], [-8.0, 3.0, 9.0]],
                              dtype=torch.float64, requires_grad=True)
        centered = scores - scores.mean(dim=-1, keepdim=True)
        rms = (centered.square().mean(dim=-1, keepdim=True) + 1e-6).sqrt()
        expected = -centered / (rms + centered.abs())
        actual = precision_bias(scores, 1e-6)
        torch.testing.assert_close(actual, expected)
        self.assertTrue(torch.autograd.gradcheck(lambda x: precision_bias(x, 1e-6), (scores,)))
        offset = torch.tensor([[3.0], [-7.0]], dtype=scores.dtype)
        torch.testing.assert_close(precision_bias(scores + offset, 1e-6), expected)
        constant = torch.ones(2, 4, requires_grad=True)
        zero = precision_bias(constant, 1e-6)
        self.assertEqual(zero.abs().max().item(), 0)
        self.assertTrue(torch.isfinite(torch.autograd.grad(zero[:, 0].sum(), constant)[0]).all())

    def test_spm_before_centering_and_pooling(self):
        torch.manual_seed(42)
        pool = PaperPAUP(8, epsilon=1e-6, mask_probability=0.35, boost=12)
        patches = torch.randn(2, 32, 8)
        raw = pool.variance_head(patches).squeeze(-1)
        content = pool.content_score(patches).squeeze(-1)
        for training in (True, False):
            with self.subTest(training=training):
                pool.train(training)
                torch.manual_seed(13)
                masked = raw + 12 * (torch.rand(raw.shape) < 0.35) if training else raw
                centered = masked - masked.mean(dim=-1, keepdim=True)
                rms = (centered.square().mean(dim=-1, keepdim=True) + 1e-6).sqrt()
                expected = (content - centered / (rms + centered.abs())).softmax(dim=-1)
                torch.manual_seed(13)
                pooled, alpha, predicted = pool(patches)
                torch.testing.assert_close(predicted, raw)
                torch.testing.assert_close(alpha, expected)
                torch.testing.assert_close(pooled, torch.einsum("bn,bnd->bd", expected, patches))
