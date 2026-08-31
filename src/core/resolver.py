from __future__ import annotations
from pathlib import Path
class SourceResolver:
    def __init__(self, roots): self.roots=[Path(x) for x in roots]
    def resolve(self, stored: str, *, size: int|None=None, duration: float|None=None)->Path:
        p=Path(stored)
        if p.exists(): return p
        name=p.name
        for root in self.roots:
            direct=root/name
            if direct.exists(): return direct
            for candidate in root.rglob(name):
                if size is None or candidate.stat().st_size==size: return candidate
        raise FileNotFoundError(f"Unable to resolve source: {stored}")
