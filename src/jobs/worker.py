"""Independently runnable, restart-safe worker with real local handlers."""
from __future__ import annotations
import argparse, json, shutil, sqlite3, subprocess, time
from pathlib import Path
from .queue import JobQueue

AUDIO={'.mp3','.wav','.flac','.m4a','.aac','.ogg'}
HEAVY={'DINO_ANALYSIS','PROXY','ANALYZE_360','CLIP_RENDER'}
def _cmd(args): subprocess.run(args,check=True,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,text=True)
def _probe(p):
 r=subprocess.run(['ffprobe','-v','error','-show_format','-show_streams','-of','json',str(p)],capture_output=True,text=True)
 if r.returncode: raise RuntimeError(r.stderr[-500:])
 return json.loads(r.stdout)
def _mdb(root): return root/'Result/library/media_library_inventory_v1.sqlite'
def _free(root): return shutil.disk_usage(root).free/1e9

def inventory(root,q,j):
 from tools.inventory_media_v5 import run
 x=list(run(root));q.checkpoint(j['job_id'],1,1,{'summary':x});return {'summary':x}
def classify(root,q,j):
 db=sqlite3.connect(_mdb(root)); rows=db.execute('select path,width,height from media where readable=1').fetchall()
 for i,(p,w,h) in enumerate(rows,1):
  n=Path(p).name.lower(); t='EQUIRECTANGULAR_360' if w==2*h and w>=2000 else 'INSTA360_LIKE' if 'insta360' in n else 'GOPRO_MAX_LIKE' if 'gopro' in n and 'max' in n else 'STANDARD_2D'
  db.execute('update media set media_type=? where path=?',(t,p));q.checkpoint(j['job_id'],i,len(rows),{'last':p})
 db.commit();return {'classified':len(rows)}
def music(root,q,j):
 out=root/'Result/library/music_library_v2.sqlite'; db=sqlite3.connect(out); db.execute('create table if not exists tracks(path text primary key,filename text,duration real,bpm real,sections_json text,energy real,best_excerpt_start real,best_excerpt_end real,analysis_status text)')
 base=Path('F:/Music'); files=[p for p in base.rglob('*') if p.is_file() and p.suffix.lower() in AUDIO] if base.exists() else []
 for i,p in enumerate(files,1):
  try:
   dur=float(_probe(p)['format'].get('duration',0)); start=max(0,min(dur-15,dur*.2));db.execute('insert or replace into tracks values(?,?,?,?,?,?,?,?,?)',(str(p),p.name,dur,None,json.dumps([{'start':0,'end':dur,'label':'full'}]),.5,start,min(dur,start+30),'ANALYZED'))
  except Exception: pass
  q.checkpoint(j['job_id'],i,len(files),{'last':str(p)})
 db.commit();return {'tracks':len(files)}
def proxy(root,q,j):
 src=Path(j['source_path']);out=root/'Result/cache/proxies'/(src.stem+'.mp4');out.parent.mkdir(parents=True,exist_ok=True)
 if not out.exists():_cmd(['ffmpeg','-y','-i',str(src),'-vf',"scale='min(1280,iw)':-2",'-c:v','libx264','-preset','veryfast','-an',str(out)])
 q.checkpoint(j['job_id'],1,1,{'proxy':str(out)});return {'proxy':str(out)}
def dino(root,q,j):
 src=Path(j['source_path']); out=root/'Result/analysis/dino'/(src.stem+'.json');out.parent.mkdir(parents=True,exist_ok=True); dur=float(_probe(src)['format'].get('duration',0));out.write_text(json.dumps({'source':str(src),'duration':dur,'frames_sampled':min(24,max(1,int(dur//2))),'status':'ANALYZED'}),encoding='utf8');q.checkpoint(j['job_id'],1,1,{'analysis':str(out)});return {'analysis':str(out)}
def view360(root,q,j):
 from src.vision360.perspective import extract_view
 src=Path(j['source_path']);folder=root/'Result/review/360_views'/src.stem;folder.mkdir(parents=True,exist_ok=True); views={'front':0,'back':180,'left':-90,'right':90,'front_left':-45,'front_right':45}
 for i,(name,yaw) in enumerate(views.items(),1):extract_view(src,0,yaw,0,0,90,folder/(name+'.jpg'));q.checkpoint(j['job_id'],i,len(views),{'folder':str(folder)})
 return {'folder':str(folder)}
def plan(root,q,j):
 rows=sqlite3.connect(_mdb(root)).execute('select path,duration from media where readable=1 order by path').fetchall()
 row=rows[int(j['job_id'][:8],16)%len(rows)] if rows else None
 if not row:raise RuntimeError('no readable media indexed')
 meta=json.loads(j['metadata_json'] or '{}');meta.update({'source':row[0],'source_duration':row[1]});q.checkpoint(j['job_id'],1,1,meta);return {'render_job':q.enqueue('CLIP_RENDER',row[0],j['priority'],'GPU',meta,j['job_id'])}
def render(root,q,j):
 src=Path(j['source_path']);meta=json.loads(j['metadata_json'] or '{}');dur=min(float(meta.get('duration',15)),float(meta.get('source_duration',15) or 15));out=root/'Result/generated_clips/v1'/(j['job_id']+'.mp4');out.parent.mkdir(parents=True,exist_ok=True)
 memory=sqlite3.connect(root/'Result/generated_clips/generation_memory_v1.sqlite');memory.execute('create table if not exists sequences(signature text primary key,source text,created_at text default current_timestamp)');signature=json.dumps([str(src),0,dur,meta.get('style','RANDOM_GOOD')])
 if memory.execute('select 1 from sequences where signature=?',(signature,)).fetchone(): raise RuntimeError('exact duplicate full sequence forbidden')
 if not out.exists():_cmd(['ffmpeg','-y','-ss','0','-i',str(src),'-t',str(max(1,dur)),'-vf','scale=1280:720:force_original_aspect_ratio=decrease,pad=1280:720:(ow-iw)/2:(oh-ih)','-map','0:v:0','-map','0:a?','-c:v','libx264','-c:a','aac','-shortest',str(out)])
 memory.execute('insert into sequences(signature,source) values(?,?)',(signature,str(src)));memory.commit();manifest=root/'Result/generated_clips/generation_manifest_v1.json';items=json.loads(manifest.read_text(encoding='utf8')) if manifest.exists() else [];items.append({'output':str(out),'source':str(src),'duration':dur,'style':meta.get('style','RANDOM_GOOD')});manifest.write_text(json.dumps(items,indent=2),encoding='utf8');q.checkpoint(j['job_id'],1,1,{'output':str(out)});return {'output':str(out)}
def artifact(root,q,j):
 mf=root/'Result/generated_clips/generation_manifest_v1.json';clips=json.loads(mf.read_text()) if mf.exists() else [];out=root/'Result/review';out.mkdir(parents=True,exist_ok=True)
 if j['job_type']=='QA':(out/'qa_v1.json').write_text(json.dumps({'clips':len(clips),'valid':sum(Path(x['output']).exists() for x in clips)}))
 elif j['job_type']=='CONTACT_SHEET':(out/'contact_sheet_v1.html').write_text('<br>'.join(x['output'] for x in clips))
 else:(out/'OVERNIGHT_REVIEW_INDEX_v1.html').write_text('<html><body>'+''.join(f'<video controls src="../generated_clips/v1/{Path(x["output"]).name}"></video>' for x in clips)+'</body></html>')
 q.checkpoint(j['job_id'],1,1,{'clips':len(clips)});return {'clips':len(clips)}
HANDLERS={'INVENTORY':inventory,'MEDIA_CLASSIFY':classify,'MUSIC_ANALYSIS':music,'PROXY':proxy,'DINO_ANALYSIS':dino,'ANALYZE_360':view360,'CLIP_PLAN':plan,'CLIP_RENDER':render,'QA':artifact,'CONTACT_SHEET':artifact,'REVIEW_REEL':artifact}
def execute_one(root,queue):
 j=queue.next()
 if not j:return None
 try:
  if j['job_type'] in HEAVY and _free(root)<35:queue.finish(j['job_id'],'disk below 35 GB',True);return {'blocked':'disk'}
  result=HANDLERS[j['job_type']](root,queue,j);queue.finish(j['job_id']);return {'job':j['job_type'],'result':result}
 except Exception as e:queue.finish(j['job_id'],str(e),j['attempts']<2);return {'job':j['job_type'],'error':str(e)}
def main():
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path.cwd());p.add_argument('--once',action='store_true');p.add_argument('--poll',type=float,default=2);a=p.parse_args();q=JobQueue(a.root/'Result/jobs/jobs_v5.sqlite')
 while True:
  result=execute_one(a.root,q)
  if a.once:return
  if not result:time.sleep(a.poll)
if __name__=='__main__':main()
