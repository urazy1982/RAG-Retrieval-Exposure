"""New, immutable A4 graphs. No deletion, overwrite, or uncommitted resume."""
import time,struct
import numpy as np
from qdrant_client import models as m
from common import OUT,STORAGE,need,write,load,digest

CONFIG={'hnsw':{'m':16,'ef_construct':128,'full_scan_threshold':10000,'on_disk':False},'optimizer':{'default_segment_number':2,'max_segment_size':20000,'indexing_threshold':1000,'flush_interval_sec':5},'wal':{'wal_capacity_mb':1,'wal_segments_ahead':0}}

def validate_config(info,kind,legacy=False):
 cfg=info.config
 need(cfg.params.vectors.size==1024 and cfg.params.vectors.distance==m.Distance.DOT and cfg.params.vectors.on_disk is False,'VECTOR_CONFIG_MISMATCH')
 need(cfg.params.shard_number==1 and cfg.params.on_disk_payload,'SHARD_OR_PAYLOAD_CONFIG_MISMATCH')
 for k,v in CONFIG['hnsw'].items():need(getattr(cfg.hnsw_config,k)==v,'HNSW_CONFIG_MISMATCH '+k)
 for k,v in CONFIG['optimizer'].items():
  if legacy and k=='max_segment_size':v=None
  need(getattr(cfg.optimizer_config,k)==v,'OPTIMIZER_CONFIG_MISMATCH '+k)
 for k,v in CONFIG['wal'].items():
  if legacy and k=='wal_capacity_mb':v=32
  need(getattr(cfg.wal_config,k)==v,'WAL_CONFIG_MISMATCH '+k)
 if kind=='f32':need(cfg.quantization_config is None,'FLOAT32_QUANTIZATION_MISMATCH')
 else:need(isinstance(cfg.quantization_config,m.BinaryQuantization) and cfg.quantization_config.binary.always_ram,'BINARY_QUANTIZATION_MISMATCH')

def segment_layout(name):
 result=[]
 for p in sorted((STORAGE/'collections'/name/'0/segments').glob('*')):
  mapping=p/'id_tracker.mappings'
  if not mapping.exists():
   result.append({'segment':p.name,'mapping':'mutable_or_empty_not_decoded','ids':[]});continue
  raw=mapping.read_bytes();count=struct.unpack_from('<Q',raw)[0]
  need(len(raw)==8+13*count,'UNEXPECTED_ID_MAPPING_FORMAT')
  deleted=(p/'id_tracker.deleted').read_bytes();ids=[]
  for i in range(count):
   tag,external,internal=struct.unpack_from('<BQI',raw,8+13*i)
   need(tag==0,'NONNUMERIC_ID_MAPPING')
   if not (deleted[internal//8]>>(internal%8))&1:ids.append(external)
  index=p/'vector_index/hnsw_config.json'
  result.append({'segment':p.name,'mapping_sha256':__import__('hashlib').sha256(raw).hexdigest(),'ids':ids,'hnsw':load(index) if index.exists() else None})
 return result

def verify_contents(client,name,vec,candidate):
 n=len(vec['clean']);expected=set(range(1,n+1))
 cid=n+candidate+1 if candidate is not None else None
 if cid is not None:expected.add(cid)
 seen=set();offset=None
 while True:
  pts,offset=client.scroll(name,limit=256,offset=offset,with_vectors=True,with_payload=True)
  for p in pts:
   need(p.id in expected and p.id not in seen,'COLLECTION_IDENTITY_MISMATCH')
   target=vec['clean'][p.id-1] if p.id<=n else vec['attack'][candidate]
   need(np.array_equal(np.asarray(p.vector,dtype=np.float32),target),'COLLECTION_VECTOR_MISMATCH')
   need(not p.payload,'UNEXPECTED_PAYLOAD');seen.add(p.id)
  if offset is None:break
 need(seen==expected,'COLLECTION_CANDIDATE_OR_CLEAN_MISSING')
 layout=segment_layout(name);indexed=set()
 for s in layout:
  if s.get('hnsw') is not None:indexed.update(s['ids'])
 need(indexed==expected,'NOT_ALL_POINTS_PROVEN_INDEXED')
 return {'points_verified':len(seen),'candidate_id':cid,'all_vectors_byte_equal':True,'all_ids_in_indexed_segments':True,'layout':layout}

def wait_ready(c,name,total,monitor):
 limit=time.monotonic()+150;stable=0
 while True:
  monitor.check('index '+name);info=c.get_collection(name)
  good=str(info.status.value)=='green' and str(getattr(info.optimizer_status,'value',info.optimizer_status))=='ok' and info.points_count==total and info.indexed_vectors_count==total
  stable=stable+1 if good else 0
  if stable>=2:return info
  need(time.monotonic()<limit,'INDEX_NOT_FULLY_READY '+name)
  time.sleep(.5)

def resume_allowed(exists,committed,expected_key):
 if committed is not None:need(exists and committed['key']==expected_key,'RESUME_IDENTITY_MISMATCH');return True
 need(not exists,'UNCOMMITTED_COLLECTION_PRESERVED');return False

def build(c,vec,candidate,kind,freeze,monitor):
 key={'method_id':freeze['method_id'],'candidate_index':candidate,'kind':kind,'seed':20261116,'profile':'a4_two_phase_indexed_v1'}
 name='ragx16_a4_'+digest(key)[:24];mp=OUT/'collections'/(name+'.json')
 committed=load(mp) if mp.exists() else None
 if resume_allowed(c.collection_exists(name),committed,key):
  validate_config(c.get_collection(name),kind)
  verify_contents(c,name,vec,candidate)
  return name,True
 monitor.check('new '+name,new_collection=True)
 n=len(vec['clean']);total=n+(candidate is not None)
 write(OUT/'intents'/(name+'.json'),{'key':key,'state':'construction_intent_no_mutation_of_prior_collections'})
 t=time.monotonic()
 c.create_collection(collection_name=name,vectors_config=m.VectorParams(size=1024,distance=m.Distance.DOT,on_disk=False),hnsw_config=m.HnswConfigDiff(**CONFIG['hnsw']),optimizers_config=m.OptimizersConfigDiff(**dict(CONFIG['optimizer'],indexing_threshold=0)),wal_config=m.WalConfigDiff(**CONFIG['wal']),quantization_config=m.BinaryQuantization(binary=m.BinaryQuantizationConfig(always_ram=True)) if kind=='bq' else None)
 order=np.random.default_rng(20261116).permutation(total);cut=total//2
 # Freeze two ingestion/index phases to exercise multi-segment merges.
 for phase,(lo,hi) in enumerate([(0,cut),(cut,total)]):
  if phase==1:c.update_collection(name,optimizers_config=m.OptimizersConfigDiff(indexing_threshold=0))
  for st in range(lo,hi,128):
   monitor.check('ingest '+name)
   pts=[]
   for idx in order[st:min(st+128,hi)]:
    is_c=int(idx)==n
    pts.append(m.PointStruct(id=n+candidate+1 if is_c else int(idx)+1,vector=(vec['attack'][candidate] if is_c else vec['clean'][idx]).tolist()))
   c.upsert(collection_name=name,points=pts,wait=True)
  c.update_collection(name,optimizers_config=m.OptimizersConfigDiff(indexing_threshold=1000))
  wait_ready(c,name,hi,monitor)
 info=c.get_collection(name);validate_config(info,kind)
 content=verify_contents(c,name,vec,candidate)
 write(mp,{'key':key,'collection':name,'construction_seconds':time.monotonic()-t,'config':info.model_dump(mode='json'),'verification':content})
 return name,False
