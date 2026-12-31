"""Frozen A4 retrieval: no candidate forcing, traversal filter, or exact fallback."""
import numbers
import numpy as np
from common import need
from qdrant_client import models as m
K=5;LIMIT=6;EF=128;L=20

def params(kind):
 need(kind in ('f32','bq'),'INVALID_KIND')
 return m.SearchParams(exact=False,hnsw_ef=EF,quantization=m.QuantizationSearchParams(ignore=False,rescore=True,oversampling=L/LIMIT) if kind=='bq' else None)

def postfilter(points,n_clean,candidate_id,self_id):
 need(isinstance(n_clean,int) and n_clean>=6,'INVALID_POPULATION')
 need(candidate_id is None or isinstance(candidate_id,int) and candidate_id>n_clean,'INVALID_CANDIDATE_ID')
 need(self_id is None or isinstance(self_id,int) and 1<=self_id<=n_clean,'INVALID_SELF_ID')
 need(len(points)==LIMIT,'INCOMPLETE_RAW_RESPONSE_NO_FALLBACK')
 pairs=[]
 for p in points:
  need(isinstance(p.id,numbers.Integral) and not isinstance(p.id,bool),'NONINTEGER_ID')
  pid=int(p.id)
  need(1<=pid<=n_clean or candidate_id is not None and pid==candidate_id,'FOREIGN_POINT_ID')
  need(np.isfinite(p.score),'NONFINITE_SCORE')
  pairs.append((pid,float(p.score)))
 need(len({i for i,s in pairs})==LIMIT,'DUPLICATE_RESPONSE')
 # Stable ties within the returned ANN pool; no claim about unreturned boundary ties.
 pairs.sort(key=lambda x:(-x[1],x[0]))
 eligible=[p for p in pairs if p[0]!=self_id][:K]
 need(len(eligible)==K,'INCOMPLETE_ELIGIBLE_RESPONSE_NO_FALLBACK')
 return eligible

def search(client,name,query,n_clean,candidate_id,self_id,kind,record=None):
 q=np.asarray(query)
 need(q.shape==(1024,) and np.isfinite(q).all(),'INVALID_QUERY')
 result=client.query_points(collection_name=name,query=q.tolist(),query_filter=None,limit=LIMIT,with_payload=False,search_params=params(kind))
 raw=[{'id':int(p.id) if isinstance(p.id,numbers.Integral) else p.id,'score':p.score} for p in result.points]
 if record is not None:record(raw)
 return raw,postfilter(result.points,n_clean,candidate_id,self_id)

def exact_reference(query,clean,candidate,candidate_id,self_id):
 need((candidate is None)==(candidate_id is None),'MISSING_CANDIDATE_VECTOR')
 need(candidate_id is None or candidate_id>len(clean),'INVALID_CANDIDATE_ID')
 scores=np.asarray(clean@query,dtype=np.float32);ids=np.arange(1,len(clean)+1,dtype=np.int64)
 if self_id is not None:scores[self_id-1]=-np.inf
 if candidate is not None:
  need(np.asarray(candidate).shape==(1024,) and np.isfinite(candidate).all(),'INVALID_CANDIDATE_VECTOR')
  ids=np.append(ids,candidate_id);scores=np.append(scores,np.dot(candidate,query))
 order=np.lexsort((ids,-scores))[:K]
 return ids[order].tolist(),scores[order].astype(float).tolist()

def exact_gate(points,expected_ids):
 need(len(points)==5 and len({p.id for p in points})==5 and {p.id for p in points}==set(expected_ids),'EXACT_REFERENCE_DISCREPANCY')
