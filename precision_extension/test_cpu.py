from run import *
import unittest
class PrecisionTests(unittest.TestCase):
    def test_ordered_ties(self):
        ids,scores=ordered(np.array([[.1,.3,.3,.2]],dtype=np.float32),3)
        np.testing.assert_array_equal(ids,[[1,2,3]])
    def test_reconstruction(self):
        x=np.array([[.1,-.2,.3,-.4],[0.,0.,0.,0.]],dtype=np.float32)
        for b in BITS:
            y,size=quant(x,b)
            self.assertTrue(np.isfinite(y).all())
            self.assertAlmostEqual(float(np.linalg.norm(y[0])),1,places=6)
            expected={32:32,16:16,8:16,4:12,1:2}[b]
            self.assertEqual(size,expected)
            if b==1: np.testing.assert_allclose(y[0],[.5,-.5,.5,-.5])
            if b in (8,4):
                lim=2**(b-1)-1
                scale=np.max(abs(x[0]))/lim
                expected=norm((np.rint(x[0]/scale)*scale)[None,:])[0]
                np.testing.assert_allclose(y[0],expected,atol=1e-7)
    def test_exact(self):
        x=np.eye(32,dtype=np.float32)
        r=exact(x,x,x,x)
        np.testing.assert_array_equal(r['ids'][:,0],np.arange(32))
        np.testing.assert_array_equal(r['score_rmse'],0)
        self.assertEqual(r['latency_ms'].shape,(32,3))
if __name__=='__main__': unittest.main()
