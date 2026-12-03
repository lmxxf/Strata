import importlib.util
from pathlib import Path
import unittest
import numpy as np

spec = importlib.util.spec_from_file_location('ref', Path(__file__).resolve().parents[2] / 'experiments/svd-int8/reference.py')
ref = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ref)

class Contract(unittest.TestCase):
    def test_budget_includes_both_scales_and_basis(self):
        for fraction, expected in [(0.125,111),(0.1875,168)]:
            r=ref.budget_rank(4096,512,fraction)
            self.assertEqual(r,expected)
            self.assertLessEqual(ref.storage_bytes(4096,512,r),fraction*2*4096*512)
            self.assertGreater(ref.storage_bytes(4096,512,r+1),fraction*2*4096*512)

    def test_singular_value_transfer_preserves_product_and_small_coordinates(self):
        rng=np.random.default_rng(7)
        u=np.linalg.qr(rng.normal(size=(64,8)))[0]
        b=np.linalg.qr(rng.normal(size=(32,8)))[0].T
        sigma=np.geomspace(1e4,1,8)
        a=u*sigma
        np.testing.assert_allclose(a@b,u@(sigma[:,None]*b),atol=1e-10,rtol=1e-10)
        raw=ref.dequantize(ref.quantize_rows(a))
        balanced=ref.dequantize(ref.quantize_rows(u))*sigma
        # This only asserts protection of small coordinates, not lower total MSE
        # or improved model answers (those require the real QA measurements).
        small_raw=np.mean((raw[:,-2:]-a[:,-2:])**2)
        small_balanced=np.mean((balanced[:,-2:]-a[:,-2:])**2)
        self.assertLess(small_balanced,small_raw/10)

    def test_sparse_latent_matches_reconstruction_with_distinct_bases_and_tail(self):
        rng=np.random.default_rng(42)
        q=rng.normal(size=(24,8)).astype(np.float32)
        segments=[]; ks=[]; vs=[]
        for start in (0,32,64):
            k=rng.normal(size=(32,16)).astype(np.float32)
            v=rng.normal(size=(32,16)).astype(np.float32)
            ak,bk=ref.seal(k,7); av,bv=ref.seal(v,7)
            segments.append((start,ak,bk,av,bv))
            ks.append(ref.dequantize(ak)@ref.dequantize(bk))
            vs.append(ref.dequantize(av)@ref.dequantize(bv))
        tail_k=rng.normal(size=(11,16)).astype(np.float32)
        tail_v=rng.normal(size=(11,16)).astype(np.float32)
        ids=np.sort(rng.choice(107,53,replace=False))
        actual=ref.attention(q,segments,tail_k,tail_v,ids)
        k=np.concatenate(ks+[tail_k])[ids]; v=np.concatenate(vs+[tail_v])[ids]
        expected=[]
        for h,query in enumerate(q):
            sl=slice((h//12)*8,(h//12+1)*8)
            logits=k[:,sl]@query/np.sqrt(8)
            p=np.exp(logits-logits.max());p/=p.sum()
            expected.append(p@v[:,sl])
        np.testing.assert_allclose(actual,expected,atol=3e-6,rtol=3e-6)

if __name__=='__main__': unittest.main()
