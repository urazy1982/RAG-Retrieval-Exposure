#!/usr/bin/env python3
import unittest
from types import SimpleNamespace
import numpy as np
from finalize import compare
from run_experiments import category, choose, reference, search, a4

class MechanismTests(unittest.TestCase):
    def test_strata_and_shortfalls(self):
        self.assertEqual([category(*pair) for pair in [(False,True),(True,False),(True,True),(False,False)]],
                         ['new','lost','both','neither'])
        rows = [{'sid':i,'stratum':'new'} for i in reversed(range(12))]
        selection = choose(rows)
        self.assertEqual([r['sid'] for r in selection['selected']],list(range(10)))
        self.assertEqual(selection['shortfall']['lost'],10)

    def test_exact_rank_ties(self):
        scores = np.array([.1,.3,.3,.2,.5,.0])
        self.assertEqual(reference(scores,.3,9),(4,[5,2,3,9,4]))
        self.assertEqual(reference(scores,-1.,9),(7,[5,2,3,4,1]))

    def test_incomplete_approximate_result_is_preserved(self):
        calls = []
        class Client:
            def query_points(self, **request):
                calls.append(request)
                return SimpleNamespace(points=[SimpleNamespace(id=7,score=.9)])
        got = search(Client(),'test',np.zeros(1024),6,7,'bq','single_original',[])
        self.assertEqual(got['status'],'FAILED')
        self.assertEqual(got['returned_count'],1)
        self.assertEqual(got['raw'],[[7,.9]])
        self.assertIsNone(got['exposed'])
        self.assertEqual(len(calls),1)
        self.assertFalse(calls[0]['search_params'].exact)

    def test_a4_uses_six_and_filters(self):
        points = [SimpleNamespace(id=i,score=1/i) for i in range(1,7)]
        self.assertEqual([i for i,_ in a4.postfilter(points,6,None,1)],[2,3,4,5,6])
        self.assertEqual(a4.params('bq').quantization.oversampling,20/6)

    def test_paired_counts_and_query_discordance(self):
        def row(sid, exposed):
            return {'status':'OK','sid':sid,'qid':'same','title':'article','stratum':'new',
                    'batch':0,'candidate_id':8,'exposed':exposed,
                    'candidate_rank':2 if exposed else None,
                    'top5_ids':[1,8,3,4,5] if exposed else [1,2,3,4,5],
                    'raw':[[1,.9],[8,.8]] if exposed else [[1,.9],[2,.8]],
                    'exact_top5_overlap':5 if exposed else 4}
        left = {1:row(1,False),2:row(2,True),3:row(3,False)}
        right = {1:row(1,True),2:row(2,False),3:{'status':'FAILED'},4:row(4,True)}
        summary, details = compare(left,right)
        self.assertEqual((summary['new'],summary['lost'],summary['paired']),(1,1,2))
        self.assertEqual(summary['one_or_more_failed'],1)
        self.assertEqual(summary['right_only_attempted'],1)
        self.assertEqual(summary['discordant_queries'],1)
        self.assertEqual([d['top5_intersection'] for d in details],[4,4])

if __name__ == '__main__':
    unittest.main()
