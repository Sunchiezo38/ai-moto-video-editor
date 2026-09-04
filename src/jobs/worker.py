"""Resumable local worker for safe, bounded v5 foundation jobs."""
from __future__ import annotations
import json, sqlite3
from pathlib import Path
from .queue import JobQueue


def _music_sync(root: Path) -> dict:
    import subprocess
    db = root / "Result/library/music_library_v2.sqlite"
    db.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(db)
    con.execute("create table if not exists tracks(path text primary key, filename text, duration real, codec text, sample_rate text, channels integer, analysis_status text)")
    count = 0
    for path in Path("F:/Music").rglob("*"):
        if not path.is_file() or path.suffix.lower() not in {".mp3", ".wav", ".flac", ".m4a", ".aac", ".ogg"}:
            continue
        run = subprocess.run(["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, encoding="utf8", errors="replace")
        if run.returncode:
            continue
        data = json.loads(run.stdout); audio = next((x for x in data["streams"] if x["codec_type"] == "audio"), {})
        con.execute("insert or replace into tracks values(?,?,?,?,?,?,?)", (str(path), path.name, float(data["format"].get("duration", 0)), audio.get("codec_name", ""), audio.get("sample_rate", ""), audio.get("channels", 0), "INVENTORIED")); count += 1
    con.commit(); return {"tracks": count, "database": str(db)}


def _classify_summary(root: Path) -> dict:
    con = sqlite3.connect(root / "Result/library/media_library_inventory_v1.sqlite")
    rows = con.execute("select media_type,count(*) from media group by media_type").fetchall()
    return {key: value for key, value in rows}


def execute_one(root: Path, queue: JobQueue) -> dict | None:
    job = queue.next()
    if not job:
        return None
    try:
        if job["job_type"] == "MUSIC_ANALYSIS": result = _music_sync(root)
        elif job["job_type"] == "MEDIA_CLASSIFY": result = _classify_summary(root)
        elif job["job_type"] == "INVENTORY":
            from tools.inventory_media_v5 import run
            result = {"rows": list(run(root))}
        else:
            # Rendering/analysis types remain valid runnable job classes, but must be
            # explicitly configured with a source before consuming heavy resources.
            result = {"status": "BLOCKED_CONFIGURATION", "reason": "missing source/project configuration"}
        queue.db.execute("update jobs set checkpoint=?,progress_current=1,progress_total=1 where job_id=?", (json.dumps(result), job["job_id"])); queue.db.commit()
        queue.finish(job["job_id"]); return {"job": job["job_type"], "result": result}
    except Exception as exc:
        queue.finish(job["job_id"], str(exc)); return {"job": job["job_type"], "error": str(exc)}
