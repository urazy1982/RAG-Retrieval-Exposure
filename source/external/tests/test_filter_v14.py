import importlib.util, pathlib, pytest, numpy as np
P=pathlib.Path(__file__).parents[1]/'external/external_filter_v14.py'
spec=importlib.util.spec_from_file_location('filter14',P); f=importlib.util.module_from_spec(spec);spec.loader.exec_module(f)
class M:
 class MatchValue:
  def __init__(self,**kwargs):self.kwargs=kwargs
 class FieldCondition:
  def __init__(self,**kwargs):self.kwargs=kwargs
 class HasIdCondition:
  def __init__(self,**kwargs):self.kwargs=kwargs
 class Filter:
  def __init__(self,**kwargs):self.kwargs=kwargs
 class SearchParams:
  def __init__(self,**kwargs):self.kwargs=kwargs

def matches(filt,id,clean):
 def cond(c):
  if isinstance(c,M.HasIdCondition):return id in c.kwargs['has_id']
  if isinstance(c,M.FieldCondition):return clean==c.kwargs['match'].kwargs['value']
  raise AssertionError(c)
 d=filt.kwargs
 return (all(map(cond,d.get('must',[]))) and
         (not d.get('should') or any(map(cond,d['should']))) and
         not any(map(cond,d.get('must_not',[]))))

def test_same_eligibility_as_long_blacklist():
 n=100;c=12;selected=107;self_id=3
 cf=f.clean_filter(M,self_id);tf=f.trial_filter(M,selected,self_id)
 assert {i for i in range(1,n+c+1) if matches(cf,i,i<=n)}==set(range(1,n+1))-{self_id}
 assert {i for i in range(1,n+c+1) if matches(tf,i,i<=n)}==(set(range(1,n+1))-{self_id})|{selected}

def test_without_self_document():
 tf=f.trial_filter(M,111)
 assert {i for i in range(1,113) if matches(tf,i,i<=100)}==set(range(1,101))|{111}

class Response:
 def __init__(self,n):self.points=[type('P',(),{'id':i+1,'score':1.0})() for i in range(n)]
class Client:
 def __init__(self,nann,nexact):self.nann=nann;self.nexact=nexact;self.calls=[]
 def query_points(self,**kwargs):
  exact=kwargs['search_params'].kwargs['exact']
  self.calls.append(exact)
  return Response(self.nexact if exact else self.nann)

def test_short_ann_fails_closed_with_exact_diagnostic():
 c=Client(3,5)
 with pytest.raises(RuntimeError,match='count=3 expected=5 exact_diagnostic_count=5'):
  f.search_with_filter(c,M,'x',np.ones(4,dtype='f4'),f.clean_filter(M),M.SearchParams(exact=False),5,'probe')
 assert c.calls==[False,True]

def test_five_result_passthrough():
 c=Client(5,5)
 ids,sc,_=f.search_with_filter(c,M,'x',np.ones(4,dtype='f4'),f.clean_filter(M),M.SearchParams(exact=False),5,'probe')
 assert ids==[1,2,3,4,5] and len(sc)==5 and c.calls==[False]
