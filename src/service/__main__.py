"""Dependency-free local dashboard; all mutations enqueue SQLite jobs."""
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs,urlparse
import json,shutil,sqlite3
from src.jobs import JobQueue
ROOT=Path.cwd();Q=JobQueue(ROOT/'Result/jobs/jobs_v5.sqlite')
_feedback=sqlite3.connect(ROOT/'Result/learning/human_editor_feedback.sqlite');_feedback.execute('create table if not exists feedback(clip text,label text,created_at text default current_timestamp)');_feedback.commit();_feedback.close()
def rows(db,sql):
 try:
  con=sqlite3.connect(db);con.row_factory=sqlite3.Row;return [dict(x) for x in con.execute(sql).fetchall()]
 except sqlite3.Error:return []
def page(title,body):return f'<!doctype html><html><body><nav><a href="/">HOME</a> <a href="/library">LIBRARY</a> <a href="/jobs">JOBS</a> <a href="/generate">GENERATE</a> <a href="/review">REVIEW</a> <a href="/music">MUSIC</a></nav><h1>{title}</h1>{body}</body></html>'
class App(BaseHTTPRequestHandler):
 def send(self,status,body,typ='text/html; charset=utf-8'):
  self.send_response(status);self.send_header('Content-Type',typ);self.end_headers();self.wfile.write(body.encode())
 def do_GET(self):
  path=urlparse(self.path).path
  if path=='/':
   media=rows(ROOT/'Result/library/media_library_inventory_v1.sqlite','select count(*) n,sum(readable) readable from media');c=Q.counts();free=shutil.disk_usage(ROOT).free/1e9;self.send(200,page('Universal Video Editor',f'<p>Inventory: {media}</p><p>Jobs: {c}</p><p>F free GB: {free:.1f}</p>'))
  elif path=='/library':self.send(200,page('Library','<pre>'+json.dumps(rows(ROOT/'Result/library/media_library_inventory_v1.sqlite','select path,media_type,duration,readable from media limit 500'),indent=2)+'</pre>'))
  elif path=='/jobs':self.send(200,page('Jobs','<pre>'+json.dumps(Q.list(),indent=2)+'</pre>'))
  elif path=='/generate':self.send(200,page('Generate','<form method="post"><label>Duration <select name="duration"><option>15</option><option>20</option><option>30</option><option>45</option></select></label><label>Style <select name="style"><option>RANDOM_GOOD</option><option>STORY</option><option>ACTION</option><option>CINEMATIC</option></select></label><label>Format <select name="format"><option>16:9</option><option>9:16</option><option>1:1</option></select></label><button>Enqueue generation</button></form>'))
  elif path=='/review':self.send(200,page('Review','<pre>'+json.dumps(rows(ROOT/'Result/learning/human_editor_feedback.sqlite','select * from feedback order by created_at desc'),indent=2)+'</pre>'))
  elif path=='/music':self.send(200,page('Music','<pre>'+json.dumps(rows(ROOT/'Result/library/music_library_v2.sqlite','select filename,duration,analysis_status from tracks'),indent=2)+'</pre>'))
  else:self.send(404,'not found')
 def do_POST(self):
  path=urlparse(self.path).path; data=parse_qs(self.rfile.read(int(self.headers.get('Content-Length',0))).decode())
  if path=='/generate':
   jid=Q.enqueue('CLIP_PLAN',priority=10,resource='CPU',metadata={'duration':int(data.get('duration',['15'])[0]),'style':data.get('style',['RANDOM_GOOD'])[0],'format':data.get('format',['16:9'])[0]});self.send(201,json.dumps({'queued':jid}),'application/json')
  elif path.startswith('/jobs/'):
   action=path.rsplit('/',1)[1];ok=getattr(Q,action)(data.get('job_id',[''])[0]) if action in {'pause','resume','cancel'} else False;self.send(200,json.dumps({'ok':ok}),'application/json')
  elif path=='/review/feedback':
   label=data.get('label',[''])[0];clip=data.get('clip',[''])[0]
   if label not in {'KEEP','REPLACE','RETIME','DROP','BAD_CROP','BORING','CONFUSING','BEST'}:self.send(400,'bad label');return
   db=sqlite3.connect(ROOT/'Result/learning/human_editor_feedback.sqlite');db.execute('create table if not exists feedback(clip text,label text,created_at text default current_timestamp)');db.execute('insert into feedback(clip,label) values(?,?)',(clip,label));db.commit();self.send(201,'saved')
  else:self.send(404,'not found')
 def log_message(self,*args):pass
if __name__=='__main__':ThreadingHTTPServer(('127.0.0.1',8765),App).serve_forever()
