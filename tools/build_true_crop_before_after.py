from pathlib import Path
import subprocess
def run(root=Path('.')):
 r=Path(root)/'Result';v2=sorted((r/'shorts/batch_v2').glob('*__primary_v2.mp4'))[:24];v3={x.name.replace('_v3','_v2'):x for x in (r/'shorts/batch_v3').glob('*__primary_v3.mp4')};d=r/'review/.true_crop';d.mkdir(parents=True,exist_ok=True);clips=[]
 for i,a in enumerate(v2):
  b=v3[a.name];o=d/f'{i:02d}.mp4';subprocess.run(['ffmpeg','-y','-ss','1','-i',str(a),'-ss','1','-i',str(b),'-filter_complex','[0:v]scale=540:960[l];[1:v]scale=540:960[r];[l][r]hstack=2','-t','1','-an','-c:v','libx264','-preset','veryfast',str(o)],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,check=True);clips.append(o)
 lst=d/'all.txt';lst.write_text(''.join("file '"+c.resolve().as_posix()+"'\n" for c in clips),encoding='utf8');subprocess.run(['ffmpeg','-y','-f','concat','-safe','0','-i',str(lst),'-c:v','libx264','-preset','veryfast','-an',str(r/'review/TRUE_CROP_BEFORE_AFTER_v1.mp4')],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,check=True)
if __name__=='__main__':run()
