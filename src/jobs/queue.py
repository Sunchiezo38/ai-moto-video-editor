from __future__ import annotations
import json, sqlite3, uuid
from enum import StrEnum
from pathlib import Path
from datetime import datetime, timezone
class JobState(StrEnum): QUEUED='QUEUED'; RUNNING='RUNNING'; PAUSED='PAUSED'; COMPLETED='COMPLETED'; FAILED='FAILED'; RETRYABLE='RETRYABLE'; BLOCKED='BLOCKED'; CANCELLED='CANCELLED'
class JobQueue:
 def __init__(self,path:Path):
  self.path=Path(path);self.path.parent.mkdir(parents=True,exist_ok=True);self.db=sqlite3.connect(self.path);self.db.row_factory=sqlite3.Row;self.db.execute('''create table if not exists jobs(job_id text primary key,job_type text,state text,priority integer,source_path text,project_id text,created_at text,started_at text,updated_at text,completed_at text,progress_current integer,progress_total integer,checkpoint text,attempts integer,last_error text,resource_class text,parent_job_id text,metadata_json text)''');self.db.execute("update jobs set state='RETRYABLE' where state='RUNNING'");self.db.commit()
 def enqueue(self,typ,source_path='',priority=0,resource='CPU',metadata=None):
  now=datetime.now(timezone.utc).isoformat();jid=uuid.uuid4().hex;self.db.execute('insert into jobs values(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)',(jid,typ,'QUEUED',priority,source_path,'',now,None,now,None,0,0,'',0,'',resource,'',json.dumps(metadata or {})));self.db.commit();return jid
 def next(self):
  r=self.db.execute("select * from jobs where state in ('QUEUED','RETRYABLE') order by priority desc,created_at limit 1").fetchone()
  if not r:return None
  now=datetime.now(timezone.utc).isoformat();self.db.execute("update jobs set state='RUNNING',started_at=?,updated_at=?,attempts=attempts+1 where job_id=?",(now,now,r['job_id']));self.db.commit();return dict(self.db.execute('select * from jobs where job_id=?',(r['job_id'],)).fetchone())
 def finish(self,jid,error=''):
  now=datetime.now(timezone.utc).isoformat();state='FAILED' if error else 'COMPLETED';self.db.execute('update jobs set state=?,completed_at=?,updated_at=?,last_error=? where job_id=?',(state,now,now,error,jid));self.db.commit()
 def list(self):return [dict(x) for x in self.db.execute('select * from jobs order by created_at desc')]
