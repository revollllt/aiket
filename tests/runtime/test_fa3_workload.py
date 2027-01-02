"""CPU reference checks for the optional FlashAttention-3 workload."""
from importlib.util import find_spec
import unittest

from examples.flashattention3.workload import check_attention


@unittest.skipUnless(find_spec('torch'), 'PyTorch required for the optional FA3 example')
class AttentionReferenceTests(unittest.TestCase):
    def test_gqa_causal_mask_and_partial_last_chunk(self) -> None:
        import torch

        generator = torch.Generator().manual_seed(1)
        q, k, v = (torch.randn(259, heads, 8, generator=generator) for heads in (4, 2, 2))
        keys, values = (tensor.repeat_interleave(2, dim=1).transpose(0, 1) for tensor in (k, v))
        scores = q.transpose(0, 1) @ keys.transpose(1, 2) / (8 ** 0.5)
        scores.masked_fill_(torch.ones(259, 259, dtype=torch.bool).triu(1), -torch.inf)
        out = (scores.softmax(-1) @ values).transpose(0, 1)
        lse = scores.logsumexp(-1)
        check_attention(q, k, v, out, lse)

        lse[3, -1] += 1
        with self.assertRaisesRegex(ValueError, 'reference mismatch'):
            check_attention(q, k, v, out, lse)
        out[0, 0, 0] = torch.nan
        with self.assertRaisesRegex(ValueError, 'reference mismatch'):
            check_attention(q, k, v, out, scores.logsumexp(-1))
