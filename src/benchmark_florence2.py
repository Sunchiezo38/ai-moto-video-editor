from __future__ import annotations

import argparse,json,time
from pathlib import Path

import cv2
from PIL import Image

from .deep_semantic_dataset_v2_1 import pack_times
from .florence_semantic_provider import Florence2SemanticProvider,semantic_conflict
from .io_utils import atomic_json


def select_representative(moments:list[dict])->list[tuple[str,dict]]:
    used=set();rows=[]
    def take(category,items,n):
        for m in items:
            if m["moment_id"] in used:continue
            used.add(m["moment_id"]);rows.append((category,m))
            if sum(x[0]==category for x in rows)>=n:return
    action=sorted(moments,key=lambda x:max(x["deep_semantics"]["candidates"].values()),reverse=True);take("action",action,5)
    take("scenic",sorted(moments,key=lambda x:x["deep_semantics"]["candidates"]["SCENIC"],reverse=True),3);take("human",sorted(moments,key=lambda x:x["human_score"],reverse=True),3);take("bad_framing",sorted(moments,key=lambda x:x["framing_v2"]["semantic_bad_angle_score"],reverse=True),3);take("boring",[x for x in moments if x["tier"]=="BORING"],3);take("ambiguous",sorted(moments,key=lambda x:abs(x["deep_semantics"]["confidence"]-.6)),3);return rows


def extract(video:Path,times:list[float])->list[Image.Image]:
    cap=cv2.VideoCapture(str(video));rows=[]
    for t in times:
        cap.set(cv2.CAP_PROP_POS_MSEC,t*1000);ok,frame=cap.read()
        if not ok:raise RuntimeError(f"decode failed {video} at {t}")
        rows.append(Image.fromarray(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)))
    cap.release();return rows


def run(output=Path("Result"),raw=Path(r"H:\Видосы с байка"),limit=20)->dict:
    moments=json.loads((output/"dataset"/"moments_v2_1.json").read_text(encoding="utf8"))["moments"];manifest=json.loads((output/"dataset"/"dataset_v2_manifest.json").read_text(encoding="utf8"));lrv={s["path"]:raw/Path(s["lrv"]).name for s in manifest["sources"]};selected=select_representative(moments)[:limit];cache=output/"dataset"/"v2_2"/"florence_cache";cache.mkdir(parents=True,exist_ok=True);provider=Florence2SemanticProvider();rows=[];started=time.time()
    for category,m in selected:
        target=cache/(m["moment_id"]+".semantic-v2.json");times=pack_times(m)[:6]
        if target.exists():evidence=json.loads(target.read_text(encoding="utf8"))["frames"]
        else:
            frames=extract(lrv[m["source_file"]],times);evidence=[]
            for t,image in zip(times,frames):evidence.append(provider.observe(image,t).__dict__)
            atomic_json(target,{"model_id":provider.model_id,"category":category,"frames":evidence})
        objects=sum(len(x["objects"]) for x in evidence);useful=sum(bool(x["scene_tags"] or x["objects"]) for x in evidence)/len(evidence);rows.append({"category":category,"moment_id":m["moment_id"],"source":str(lrv[m["source_file"]]),"frames":evidence,"caption_usefulness":round(useful,3),"grounded_objects":objects,"semantic_conflict":semantic_conflict(evidence)})
        print(f"benchmark {len(rows)}/{len(selected)} {category} {m['moment_id']}",flush=True)
    elapsed=time.time()-started;report={"model_id":provider.model_id,"device":provider.device,"moments":len(rows),"frames":sum(len(x["frames"]) for x in rows),"elapsed_seconds":round(elapsed,2),"sec_per_frame":round(elapsed/max(1,sum(len(x["frames"]) for x in rows)),3),"sec_per_moment":round(elapsed/max(1,len(rows)),3),"peak_vram_mib":provider.peak_vram_mib,"oom":False,"mean_caption_usefulness":round(sum(x["caption_usefulness"] for x in rows)/len(rows),3),"grounded_objects":sum(x["grounded_objects"] for x in rows),"rows":rows};atomic_json(output/"reports"/"florence2_benchmark_v1.json",report);(output/"reports"/"florence2_benchmark_v1.txt").write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding="utf8");return report


def main(argv=None):
    p=argparse.ArgumentParser();p.add_argument("--output",default="Result");p.add_argument("--raw",default=r"H:\Видосы с байка");p.add_argument("--limit",type=int,default=20);a=p.parse_args(argv);print(json.dumps(run(Path(a.output),Path(a.raw),a.limit),ensure_ascii=False));return 0
if __name__=="__main__":raise SystemExit(main())
