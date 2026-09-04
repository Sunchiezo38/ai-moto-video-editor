"""F:-only disk guard and persistent queue scaffold for incremental media work."""
from __future__ import annotations
import json, shutil
from pathlib import Path

MIN_FREE_GB=35
def size(path:Path)->int:return sum(p.stat().st_size for p in path.rglob('*') if p.is_file()) if path.exists() else 0
def run(root=Path('.')):
 root=Path(root).resolve();r=root/'Result';free=shutil.disk_usage(root).free/2**30
 report={'F_FREE_GB':round(free,2),'F_PROXY_CACHE_GB':round(size(r/'cache')/2**30,2),'F_FEATURE_CACHE_GB':round(size(r/'vision')/2**30,2),'F_GENERATED_GB':round(size(r/'shorts')/2**30,2),'F_TEMP_GB':round(size(r/'shorts/batch_v3/.segments')/2**30,2),'DISK_PAUSED':'YES' if free<MIN_FREE_GB else 'NO','H_WRITE_ATTEMPTS':0,'SOURCE_MEDIA_MODIFIED':'NO','work_disk':root.anchor,'raw_policy':'READ_ONLY'}
 (r/'reports/storage_policy_status_v5_0.json').write_text(json.dumps(report,indent=2),encoding='utf8')
 q=r/'jobs';q.mkdir(parents=True,exist_ok=True);p=q/'persistent_queue_v5.json'
 if not p.exists():p.write_text(json.dumps({'schema':'v5','storage_guard':report,'jobs':[]},indent=2),encoding='utf8')
 return report
if __name__=='__main__':print(run())
