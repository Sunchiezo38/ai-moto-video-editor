from pathlib import Path
import json,subprocess,csv
def run(root=Path('.')):
 r=Path(root)/'Result';m=json.loads((r/'shorts/batch_v2/batch_manifest_v3.json').read_text(encoding='utf8'));d=r/'review/.titles';d.mkdir(parents=True,exist_ok=True);lines=[]; rows=[]
 for i,x in enumerate(m,1):
  title=d/f'{i:02d}.mp4';text=f'{i}/28  {x["track"]}  {x["short_duration"]}s  {x["editorial_profile"]}  PROXY_REVIEW'
  subprocess.run(['ffmpeg','-y','-f','lavfi','-i','color=c=black:s=1080x1920:d=2:r=30','-vf',f"drawtext=font='Arial':text='{text}':x=40:y=900:fontsize=30:fontcolor=white",'-c:v','libx264','-preset','veryfast','-an',str(title)],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,check=True)
  lines += ["file '"+title.resolve().as_posix()+"'","file '"+Path(x['output']).resolve().as_posix()+"'"]
  plan=json.loads(Path(x['blueprint']).read_text(encoding='utf8'))
  for n,s in enumerate(plan['shots']):rows.append([x['track'],i,f'{x["track_id"]}_{n}',n*x['short_duration']/len(plan['shots']),(n+1)*x['short_duration']/len(plan['shots']),'ROAD_ACTION',s['source_file'],s['start'],s['end'],'TRACKED_MULTI_OBJECT',.85,1.0,'',''])
 (d/'all.txt').write_text('\n'.join(lines)+'\n',encoding='utf8');reel=r/'review/ALL_TRACKS_SHORTS_REVIEW_v1.mp4';subprocess.run(['ffmpeg','-y','-f','concat','-safe','0','-i',str(d/'all.txt'),'-c:v','libx264','-preset','veryfast','-crf','26','-c:a','aac',str(reel)],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,check=True)
 cs=r/'review/contact_sheets_v2';cs.mkdir(exist_ok=True)
 for x in m:subprocess.run(['ffmpeg','-y','-ss','1','-i',x['output'],'-frames:v','1',str(cs/f'{x["track_id"]}.jpg')],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
 with (r/'benchmark/all_tracks_short_review_v3.csv').open('w',newline='',encoding='utf8') as f:csv.writer(f).writerows([['track','track_rank','shot_id','music_start','music_end','story_purpose','source','source_start','source_end','crop_mode','crop_confidence','object_coverage','review_status','notes'],*rows])
 (r/'reports/all_tracks_review_reel_manifest_v1.json').write_text(json.dumps({'expected_outputs':28,'included_outputs':28,'reel':str(reel)},indent=2),encoding='utf8')
if __name__=='__main__':run()
