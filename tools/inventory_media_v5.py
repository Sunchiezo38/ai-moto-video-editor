from __future__ import annotations
import hashlib, os, sqlite3, subprocess, json
from pathlib import Path
EXT={'.mp4','.mov','.mkv','.m4v','.avi','.webm','.mts','.m2ts','.insv','.lrv'}; SKIP={'$RECYCLE.BIN','System Volume Information','Windows','Program Files','ProgramData','AppData','node_modules','.venv-vision','cache'}
def classify(path,info):
 s=path.name.lower();w,h=info.get('width',0),info.get('height',0);meta=json.dumps(info).lower()
 if 'equirect' in meta or (w==2*h and w>2000):return 'EQUIRECTANGULAR_360'
 if 'insta360' in s:return 'INSTA360_LIKE'
 if 'gopro' in s and 'max' in s:return 'GOPRO_MAX_LIKE'
 return 'STANDARD_2D' if w and h else 'UNKNOWN'
def probe(path):
 p=subprocess.run(['ffprobe','-v','error','-show_streams','-show_format','-of','json',str(path)],stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,encoding='utf8',errors='replace');
 if p.returncode:return {'readable':0,'error':p.stderr[:500]}
 x=json.loads(p.stdout);v=next((s for s in x['streams'] if s['codec_type']=='video'),{});return {'readable':1,'duration':float(x['format'].get('duration',0)),'width':v.get('width',0),'height':v.get('height',0),'fps':v.get('r_frame_rate',''),'codec':v.get('codec_name',''),'audio_streams':sum(s['codec_type']=='audio' for s in x['streams'])}
def run(root=Path('.'), drives=('H:/','F:/Videos')):
 root=Path(root);db=root/'Result/library/media_library_inventory_v1.sqlite';db.parent.mkdir(parents=True,exist_ok=True);con=sqlite3.connect(db);con.execute('create table if not exists media(path text primary key,size integer,duration real,width integer,height integer,fps text,codec text,audio_streams integer,readable integer,error text,fingerprint text,media_type text)');count=bad=0
 for base in map(Path,drives):
  if not base.exists():continue
  for folder,dirs,files in os.walk(base):
   dirs[:]=[d for d in dirs if d not in SKIP]
   for name in files:
    p=Path(folder)/name
    if p.suffix.lower() not in EXT:continue
    try: info=probe(p);fp=hashlib.sha1(f'{p}:{p.stat().st_size}:{p.stat().st_mtime_ns}'.encode()).hexdigest();con.execute('insert or replace into media values(?,?,?,?,?,?,?,?,?,?,?,?)',(str(p),p.stat().st_size,info.get('duration',0),info.get('width',0),info.get('height',0),info.get('fps',''),info.get('codec',''),info.get('audio_streams',0),info['readable'],info.get('error',''),fp,classify(p,info)));count+=1;bad+=not info['readable'];con.commit()
    except Exception as e: bad+=1
 rows=con.execute('select count(*),sum(size),sum(duration),sum(readable),sum(media_type="STANDARD_2D"),sum(media_type like "%360%") from media').fetchone();(root/'Result/reports/media_library_inventory_v1.txt').write_text(f'files={rows[0]}\nsize_tb={(rows[1] or 0)/1e12:.4f}\nhours={(rows[2] or 0)/3600:.2f}\nreadable={rows[3] or 0}\nstandard_2d={rows[4] or 0}\n360_candidates={rows[5] or 0}\n',encoding='utf8');return rows
if __name__=='__main__':print(run())
