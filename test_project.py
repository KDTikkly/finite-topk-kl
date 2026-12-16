import itertools
import unittest

import torch

from project import project


class ProjectionTest(unittest.TestCase):
    def test_vertices_and_independent_sorted_solution(self):
        rng = torch.Generator().manual_seed(471)
        for m in range(1, 9):
            for k in (1, 3, 7):
                s = torch.randn(24, k+m, dtype=torch.double, generator=rng) * 4
                raw = torch.randn(24, k, dtype=torch.double, generator=rng)
                head = raw.sort(-1, descending=True).values
                idx = torch.arange(k).expand(24, k)
                log_r, bound, passes, active = project(s, idx, head, 1e-11, with_active=True)
                a = head.softmax(-1)
                b = a[:, -1:]
                # Independent prefix maximization on sorted student tail scores.
                h = (a * (s[:, :k] - a.log())).sum(-1, keepdim=True)
                v = (s[:, k:] - b.log()).sort(descending=True).values
                js = torch.arange(1, m+1, dtype=torch.double)
                levels = (h + b*v.cumsum(-1))/(1 + b*js)
                level = torch.cat([h, levels], -1).max(-1, keepdim=True).values
                sorted_result = torch.cat((level+a.log(), torch.minimum(
                    s[:, k:], level+b.log())), -1).log_softmax(-1)
                torch.testing.assert_close(log_r, sorted_result, atol=1e-10, rtol=0)
                self.assertLessEqual(passes, m+2)
                # All vertices of the score box, in probability coordinates.
                corners = torch.tensor(list(itertools.product([0., 1.], repeat=m)),
                                       dtype=torch.double)
                tail = b[:, None, :] * corners
                p = torch.cat([a[:,None,:].expand(-1,len(corners),-1), tail],-1)
                p /= p.sum(-1,keepdim=True)
                delta = log_r - s.log_softmax(-1)
                worst = (p * delta[:,None,:]).sum(-1).min(-1).values
                self.assertGreaterEqual(bound.min().item(), -1e-10)
                torch.testing.assert_close(worst, bound, atol=1e-10, rtol=0)
                torch.testing.assert_close((log_r.exp()*delta).sum(-1), worst,
                                           atol=1e-10, rtol=0)
                # Replace only the conditional distribution inside the active set.
                q = s.log_softmax(-1)
                cond = log_r.masked_fill(~active, -torch.inf).log_softmax(-1)
                mass = q.masked_fill(~active, -torch.inf).logsumexp(-1, keepdim=True)
                delta_s = torch.where(active, cond + mass - q, 0.)
                cond_kl = (cond.exp() * delta_s).sum(-1)
                gains = (p * delta_s[:,None,:]).sum(-1)
                lower = (p * active[:,None,:]).sum(-1) * cond_kl[:,None]
                self.assertTrue((gains >= lower-1e-10).all())
                # Shifts in either set of relative scores have no effect.
                again = project(log_r+31, idx, head-7, 1e-11)[0]
                torch.testing.assert_close(log_r, again, atol=1e-10, rtol=0)

    def test_float32_roundoff(self):
        rng = torch.Generator().manual_seed(481)
        z = torch.randn(32, 4096, generator=rng) * 4 + 35
        head, idx = torch.randn(32, 4096, generator=rng).topk(16)
        single, _, _ = project(z, idx, head)
        double, _, _ = project(z.double(), idx, head.double(), 1e-11)
        torch.testing.assert_close(single.double(), double, atol=4e-5, rtol=0)

    def test_shuffled_head_and_no_tail(self):
        z = torch.tensor([[2., 1., 3.]], dtype=torch.double)
        idx = torch.tensor([[2,0,1]])
        lp, bound, _ = project(z, idx, z.gather(1,idx))
        torch.testing.assert_close(lp, z.log_softmax(-1))
        self.assertAlmostEqual(bound.item(), 0., places=12)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
