from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.jobs import JobQueue
from src.jobs.worker import execute_one

root = Path('.').resolve(); queue = JobQueue(root / 'Result/jobs/jobs_v5.sqlite')
if not queue.list():
    for kind, priority, resource in [('INVENTORY', 20, 'CPU'), ('MEDIA_CLASSIFY', 15, 'CPU'), ('MUSIC_ANALYSIS', 10, 'CPU'), ('DINO_ANALYSIS', 5, 'GPU'), ('CLIP_PLAN', 4, 'CPU')]:
        queue.enqueue(kind, priority=priority, resource=resource)
while True:
    job = queue.next()
    if not job or job['resource_class'] == 'GPU': break
    queue.db.execute("update jobs set state='QUEUED' where job_id=?", (job['job_id'],)); queue.db.commit()
    print(execute_one(root, queue))
