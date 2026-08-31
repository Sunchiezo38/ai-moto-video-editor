from __future__ import annotations
import json
from pathlib import Path
from typing import Any
from .models import SCHEMA_VERSION

class ArtifactStore:
    def __init__(self, root: str | Path = ".", output: str | Path = "Result", source: str | Path | None = None, music: str | Path = "music"):
        self.root=Path(root); self.output=self.root/ output; self.cache=self.output/"cache"; self.source=Path(source) if source else self.root/"input"; self.music=self.root/music
    def path(self, *parts: str) -> Path: return self.output.joinpath(*parts)
    def write(self, relative: str, data: Any) -> Path:
        p=self.path(relative); p.parent.mkdir(parents=True,exist_ok=True); p.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding="utf-8"); return p
    def read(self, relative: str, *, validate: bool=True) -> Any:
        data=json.loads(self.path(relative).read_text(encoding="utf-8"))
        if validate and isinstance(data,dict) and data.get("schema_version") not in (None,SCHEMA_VERSION,"1.0"):
            raise ValueError(f"Unsupported artifact schema: {data.get('schema_version')}")
        return data
