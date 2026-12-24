"""Run with python scripts/test_c.py. Does not require GPU, weights or TALENT data."""
import unittest
import numpy as np
from run_c import nested, jobs, SWITCH
from tabicl._sklearn.preprocessing import EnsembleGenerator


class ExperimentTest(unittest.TestCase):
    def test_prefixes(self):
        for counts in ([400,138,1,1],[100,101,101],[15082,7966,12340],[5,4],[200,312]):
            y=np.repeat(np.arange(len(counts)),counts)
            batches=list(nested(y,0))
            self.assertEqual(len(batches[-1]),min(len(y),32768))
            for i,a in enumerate(batches):
                self.assertEqual(len(set(a)),len(a))
                self.assertEqual(set(y[a]),set(y))
                if i:
                    self.assertTrue(np.array_equal(a[:len(batches[i-1])],batches[i-1]))
            self.assertTrue(np.array_equal(batches[0],next(nested(y,0))))
            self.assertFalse(np.array_equal(batches[0],next(nested(y,1))))

    def test_grid(self):
        y=np.arange(35388)%3
        self.assertEqual([len(i) for i,_,_ in jobs('E2',y,0,32768)],[256*2**j for j in range(8)])
        self.assertEqual(len(list(jobs('E3',y,0,32768))),12)
        self.assertEqual(len(list(jobs('E2',y,0,16384))),7)

    def test_effective_count(self):
        rng=np.random.default_rng(4)
        x=rng.normal(size=(100,18))
        for k in (2,4,7):
            for e in (4,32):
                for name,opt in SWITCH.items():
                    g=EnsembleGenerator(classification=True,n_estimators=e,random_state=0,**opt).fit(x,np.arange(100)%k)
                    self.assertEqual(sum(map(len,g.ensemble_configs_.values())),min(e,2*k) if name=='no_feature' else e)
                    if name=='no_class':
                        self.assertTrue(all(list(p)==list(range(k)) for ps in g.class_shuffles_.values() for p in ps))
                    if name=='no_power':
                        self.assertEqual(list(g.ensemble_configs_),['none'])

if __name__=='__main__':
    unittest.main()
