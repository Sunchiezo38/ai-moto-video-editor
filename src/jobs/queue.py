"""Persistent, restart-safe local job queue."""
from __future__ import annotations
import json, sqlite3, threading, uuid
from datetime import datetime, timezone
from enum import StrEnum
from pathlib import Path

class JobState(StrEnum):
    QUEUED="QUEUED"; RUNNING="RUNNING"; PAUSED="PAUSED"; COMPLETED="COMPLETED"; FAILED="FAILED"; RETRYABLE="RETRYABLE"; BLOCKED="BLOCKED"; CANCELLED="CANCELLED"
def _now(): return datetime.now(timezone.utc).isoformat()

class JobQueue:
    """SQLite queue. Short-lived connections make worker restarts safe."""
    def __init__(self,path:Path):
        self.path=Path(path); self.path.parent.mkdir(parents=True,exist_ok=True); self._lock=threading.Lock()
        with self._connect() as db:
            db.execute('create table if not exists jobs(job_id text primary key,job_type text not null,state text not null,priority integer,source_path text,project_id text,created_at text,started_at text,updated_at text,completed_at text,progress_current integer,progress_total integer,checkpoint text,attempts integer,last_error text,resource_class text,parent_job_id text,metadata_json text)')
            db.execute('create index if not exists jobs_ready on jobs(state,priority,created_at)')
            db.execute("update jobs set state='RETRYABLE',updated_at=? where state='RUNNING'",(_now(),))
    def _connect(self):
        db=sqlite3.connect(self.path,timeout=30,isolation_level=None); db.row_factory=sqlite3.Row; db.execute('pragma journal_mode=WAL'); return db
    def enqueue(self,typ,source_path='',priority=0,resource='CPU',metadata=None,parent_job_id='',project_id=''):
        now=_now(); jid=uuid.uuid4().hex
        with self._connect() as db: db.execute('insert into jobs values(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)',(jid,typ,JobState.QUEUED,priority,str(source_path),project_id,now,None,now,None,0,0,'{}',0,'',resource.upper(),parent_job_id,json.dumps(metadata or {})))
        return jid
    def get(self,jid):
        with self._connect() as db: row=db.execute('select * from jobs where job_id=?',(jid,)).fetchone()
        return dict(row) if row else None
    def list(self,limit=500):
        with self._connect() as db: rows=db.execute('select * from jobs order by created_at desc limit ?',(limit,)).fetchall()
        return [dict(x) for x in rows]
    def next(self,allowed_resources=('CPU','GPU','IO')):
        with self._lock, self._connect() as db:
            db.execute('begin immediate'); marks=','.join('?'*len(allowed_resources))
            row=db.execute(f"select j.* from jobs j left join jobs p on p.job_id=j.parent_job_id where j.state in ('QUEUED','RETRYABLE') and j.resource_class in ({marks}) and (j.parent_job_id='' or p.state='COMPLETED') order by j.priority desc,j.created_at limit 1",tuple(allowed_resources)).fetchone()
            if not row: db.execute('commit'); return None
            now=_now(); db.execute("update jobs set state='RUNNING',started_at=coalesce(started_at,?),updated_at=?,attempts=attempts+1 where job_id=?",(now,now,row['job_id'])); db.execute('commit')
        return self.get(row['job_id'])
    def checkpoint(self,jid,current,total,data=None):
        with self._connect() as db: db.execute("update jobs set progress_current=?,progress_total=?,checkpoint=?,updated_at=? where job_id=? and state='RUNNING'",(current,total,json.dumps(data or {}),_now(),jid))
    def finish(self,jid,error='',retryable=False):
        state=JobState.RETRYABLE if retryable else (JobState.FAILED if error else JobState.COMPLETED)
        with self._connect() as db: db.execute('update jobs set state=?,completed_at=?,updated_at=?,last_error=? where job_id=?',(state,_now() if state in (JobState.COMPLETED,JobState.FAILED) else None,_now(),str(error),jid))
    def _transition(self,jid,old,new):
        with self._connect() as db: cur=db.execute(f"update jobs set state=?,updated_at=? where job_id=? and state in ({','.join('?'*len(old))})",(new,_now(),jid,*old))
        return bool(cur.rowcount)
    def pause(self,jid): return self._transition(jid,(JobState.QUEUED,JobState.RETRYABLE,JobState.RUNNING),JobState.PAUSED)
    def resume(self,jid): return self._transition(jid,(JobState.PAUSED,JobState.BLOCKED),JobState.QUEUED)
    def cancel(self,jid): return self._transition(jid,(JobState.QUEUED,JobState.RETRYABLE,JobState.RUNNING,JobState.PAUSED,JobState.BLOCKED),JobState.CANCELLED)
    def counts(self):
        with self._connect() as db: rows=db.execute('select state,count(*) n from jobs group by state').fetchall()
        return {x['state']:x['n'] for x in rows}
