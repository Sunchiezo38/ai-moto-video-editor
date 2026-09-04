"""Minimal local read-only dashboard and asynchronous queue entrypoint."""
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
import json
from src.jobs import JobQueue
ROOT=Path.cwd();Q=JobQueue(ROOT/'Result/jobs/jobs_v5.sqlite')
class App(BaseHTTPRequestHandler):
 def do_GET(self):
  if self.path.startswith('/jobs'):body=json.dumps(Q.list(),indent=2)
  elif self.path.startswith('/generate'):
   jid=Q.enqueue('CLIP_PLAN',priority=10,resource='GPU',metadata={'requested_from':'service'});body=json.dumps({'queued':jid})
  else:body='<html><body><h1>Universal Video Editor</h1><a href="/library">LIBRARY</a> <a href="/jobs">JOBS</a> <a href="/generate">GENERATE</a> <a href="/review">REVIEW</a> <a href="/music">MUSIC</a></body></html>'
  self.send_response(200);self.send_header('Content-Type','application/json' if self.path.startswith(('/jobs','/generate')) else 'text/html');self.end_headers();self.wfile.write(body.encode())
 def log_message(self,*a):pass
if __name__=='__main__':ThreadingHTTPServer(('127.0.0.1',8765),App).serve_forever()
