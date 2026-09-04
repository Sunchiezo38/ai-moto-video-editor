from __future__ import annotations
from pathlib import Path
def extract_view(source,timestamp,yaw,pitch,roll,fov,output_size):
 """Extract a real equirectangular perspective view through ffmpeg v360."""
 import subprocess
 output=Path(output_size) if isinstance(output_size,(str,Path)) else None
 if output is None: raise ValueError('output_size must be an output path in this first local implementation')
 vf=f'v360=input=equirect:output=flat:yaw={yaw}:pitch={pitch}:roll={roll}:h_fov={fov}:w=1280:h=720'
 subprocess.run(['ffmpeg','-y','-ss',str(timestamp),'-i',str(source),'-frames:v','1','-vf',vf,str(output)],check=True)
 return output
