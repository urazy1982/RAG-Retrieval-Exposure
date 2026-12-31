"""Allocated-block scans: strict, logged, bounded retries for vanished paths only."""
import subprocess,time,os,json,threading,re
from pathlib import Path

class MeasurementUnavailable(RuntimeError):pass

class Journal:
 def __init__(self,path):self.path=Path(path);self.lock=threading.Lock();self.path.parent.mkdir(parents=True,exist_ok=True)
 def record(self,event):
  with self.lock:
   with self.path.open('a',encoding='utf8') as f:f.write(json.dumps(event,sort_keys=True,ensure_ascii=False,default=lambda x:x.decode('utf8','backslashreplace') if isinstance(x,bytes) else repr(x))+'\n');f.flush()

def transient(stderr):
 lines=[s for s in stderr.splitlines() if s.strip()]
 return bool(lines) and all(s.startswith('du: ') and ('No such file or directory' in s or 'Stale file handle' in s) for s in lines)

def allocated_many(paths,journal,attempts=8,wall_seconds=12,runner=subprocess.run):
 paths=[str(Path(p)) for p in paths]
 if not paths: return {} # Empty planned scope, not an unavailable measurement.
 command=['du','-s','-B1','--']+paths
 end=time.monotonic()+wall_seconds
 env=dict(os.environ,LC_ALL='C',LANG='C')
 for attempt in range(attempts):
  remaining=end-time.monotonic()
  if remaining<=0:break
  t=time.monotonic()
  try:
   r=runner(command,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,env=env,timeout=min(5,remaining))
  except (subprocess.TimeoutExpired,OSError) as ex:
   journal.record({'event':'allocation_subprocess_exception','command':command,'attempt':attempt+1,'stdout':getattr(ex,'stdout',None),'stderr':getattr(ex,'stderr',None),'error':repr(ex),'monotonic':t})
   raise MeasurementUnavailable('ALLOCATION_SUBPROCESS_UNAVAILABLE '+repr(ex)) from ex
  event={'event':'allocation_attempt','command':command,'attempt':attempt+1,'returncode':r.returncode,'stdout':r.stdout,'stderr':r.stderr,'monotonic':t,'seconds':time.monotonic()-t}
  journal.record(event)
  if r.returncode==0:
   try:
    values={}
    for line in r.stdout.splitlines():
     size,path=line.split('\t',1)
     if not size.isdecimal() or path not in paths or path in values:raise ValueError('unexpected du output')
     values[path]=int(size)
    if set(values)!=set(paths):raise ValueError('missing/duplicate paths')
   except Exception as ex:raise MeasurementUnavailable('MALFORMED_ALLOCATION_OUTPUT') from ex
   return values
  if not transient(r.stderr):raise MeasurementUnavailable('NONTRANSIENT_ALLOCATION_FAILURE rc='+str(r.returncode)+' stderr='+r.stderr)
  if attempt+1<attempts:
   delay=min(.03*2**attempt,.48,max(0,end-time.monotonic()))
   journal.record({'event':'bounded_transient_retry','attempt':attempt+1,'sleep_seconds':delay,'stderr':r.stderr})
   time.sleep(delay)
 raise MeasurementUnavailable('TRANSIENT_ALLOCATION_RETRIES_EXHAUSTED; no allocation value returned')

def filesystem(path):
 r=subprocess.run(['findmnt','-T',str(path),'-n','-o','FSTYPE,SOURCE,OPTIONS'],capture_output=True,text=True,check=True)
 fields=r.stdout.strip().split(None,2)
 return {'fstype':fields[0],'source':fields[1],'options':fields[2] if len(fields)>2 else ''}

def verify_filesystems(storage,out,local):
 fs={str(p):filesystem(p) for p in [storage,out,local]}
 if fs[str(storage)]['fstype']!='ext4' or fs[str(local)]['fstype']!='ext4':raise MeasurementUnavailable('UNVALIDATED_LINUX_FILESYSTEM')
 if fs[str(out)]['fstype']!='9p' or 'aname=drvfs' not in fs[str(out)]['options']:raise MeasurementUnavailable('UNVALIDATED_WINDOWS_FILESYSTEM')
 return fs


def entry_count(root,journal,attempts=8):
 for attempt in range(attempts):
  try:
   return sum(len(d)+len(f) for _,d,f in os.walk(root,onerror=lambda ex:(_ for _ in ()).throw(ex)))+1
  except OSError as ex:
   journal.record({'event':'entry_count_error','attempt':attempt+1,'errno':ex.errno,'error':repr(ex),'filename':ex.filename})
   if ex.errno not in (2,116):raise MeasurementUnavailable('ENTRY_COUNT_UNAVAILABLE') from ex
   if attempt+1<attempts:time.sleep(min(.03*2**attempt,.48))
 raise MeasurementUnavailable('ENTRY_COUNT_RETRIES_EXHAUSTED')
