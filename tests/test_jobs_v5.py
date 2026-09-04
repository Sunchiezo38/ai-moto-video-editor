from src.jobs import JobQueue


def test_queue_persists_and_recovers_running_job(tmp_path):
    path = tmp_path / "jobs.sqlite"; first = JobQueue(path)
    first.enqueue("INVENTORY", priority=2)
    assert first.next()["state"] == "RUNNING"
    second = JobQueue(path)
    assert second.list()[0]["state"] == "RETRYABLE"


def test_priority_order(tmp_path):
    queue = JobQueue(tmp_path / "jobs.sqlite")
    queue.enqueue("CLIP_PLAN", priority=1); queue.enqueue("MEDIA_CLASSIFY", priority=5)
    assert queue.next()["job_type"] == "MEDIA_CLASSIFY"
