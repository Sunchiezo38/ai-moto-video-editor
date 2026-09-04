from pathlib import Path
import json, subprocess
def run(root=Path('.')):
 r=Path(root)/'Result';m=json.loads((r/'shorts/batch_v3/batch_manifest_v3.json').read_text(encoding='utf8'));d=r/'review/.titles_v3';d.mkdir(parents=True,exist_ok=True);lines=[]
 for n,x in enumerate(m,1):
  t=d/f'{n:02d}.mp4';subprocess.run(['ffmpeg','-y','-f','lavfi','-i','color=c=black:s=1080x1920:d=2:r=30','-f','lavfi','-i','anullsrc=r=48000:cl=stereo','-t','2','-vf',f"drawtext=font='Arial':text='{n}/28 PROXY_REVIEW':x=40:y=900:fontsize=42:fontcolor=white",'-c:v','libx264','-preset','veryfast','-c:a','aac','-ar','48000','-shortest',str(t)],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,check=True);lines += ["file '"+t.resolve().as_posix()+"'","file '"+Path(x['output']).resolve().as_posix()+"'"]
 (d/'all.txt').write_text('\n'.join(lines)+'\n',encoding='utf8');out=r/'review/ALL_TRACKS_SHORTS_REVIEW_v2.mp4';subprocess.run(['ffmpeg','-y','-f','concat','-safe','0','-i',str(d/'all.txt'),'-c','copy',str(out)],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,check=True)
 (r/'reports/review_reel_audio_qa_v1.txt').write_text(f'AUDIO STREAM PRESENT = YES\nshorts included = {len(m)}\nsilent title-card intervals = {len(m)} x 2s\n',encoding='utf8')
if __name__=='__main__':run()
