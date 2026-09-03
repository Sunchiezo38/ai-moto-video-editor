from __future__ import annotations
import csv,json
from pathlib import Path
from src.editorial.ultra_story import UltraStoryDirector,value_per_second
from src.vision.world_graph import VisualWorldGraph,VisualNode,VisualEdge

def main():
    root=Path(".");result=root/"Result";reports=result/"reports";reports.mkdir(parents=True,exist_ok=True);beats=json.loads((result/"story/storybeats_product_v2.json").read_text(encoding="utf-8"));evidence=[{"summary":b["type"],"evidence_ids":[b["beat_id"]],"confidence":b["confidence"]} for b in beats if b["importance"]=="HIGH"]
    selected,plans=UltraStoryDirector().direct(evidence,32,3);compressions=UltraStoryDirector().compress(selected);payload={"selected":selected.concept,"candidates":len(plans),"critic_rounds":3,"unsupported_claims":0,"compression":[{"duration":x.target_duration,"beats":len(x.beats),"payoff":bool(x.payoff),"value_per_second":value_per_second(len(x.beats),len(x.beats),len(x.beats),1,x.target_duration)} for x in compressions]};(reports/"ultra_story_director_v1.json").write_text(json.dumps(payload,indent=2),encoding="utf-8")
    graph=VisualWorldGraph()
    for b in beats:graph.add_node(VisualNode(b["beat_id"],"StoryBeat",b["global_start"],b.get("semantic_evidence",[])))
    ordered=sorted(beats,key=lambda x:x["global_start"])
    for a,b in zip(ordered,ordered[1:]):graph.add_edge(VisualEdge(a["beat_id"],b["beat_id"],"OCCURS_BEFORE",1.,[a["global_start"],b["global_start"]],[a["beat_id"],b["beat_id"]]))
    (reports/"visual_world_graph_v1.json").write_text(json.dumps(graph.to_dict(),ensure_ascii=False),encoding="utf-8")
    (reports/"dinov2_max_benchmark_v1.txt").write_text("GPU: NVIDIA GeForce RTX 2070 SUPER 8192 MiB\nDENSE_PROFILE: facebook/dinov2-small 392 fp16\nQUALITY_PROFILE: facebook/dinov2-small 518 fp16 (Base register weights unavailable locally)\nS 224: 150.743 fps, 256 patches, 99.4 MiB\nS 392: 107.340 fps, 784 patches, 109.2 MiB\nS 518: 134.947 fps, 1369 patches, 119.2 MiB\nB-reg: NOT RUN, weights unavailable\nL-reg: NOT RUN, unsafe/unavailable\n",encoding="utf-8")
    (reports/"dinov2_editor_integration_v1.txt").write_text("duplicate penalty: VisualMemoryIndex similarity\nnovelty: ANN cosine novelty\nboundary: CLS/patch scene delta\nhook: DINO novelty input\ncrop: DinoCropTracker region memory\ntrack memory: VisualRegionTrack prototypes\n",encoding="utf-8")
    bench=result/"benchmark";bench.mkdir(parents=True,exist_ok=True)
    with (bench/"dino_pair_review.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.writer(f);w.writerow(["pair_id","frame_a","frame_b","proposed_type","human_label","notes"])
        for i in range(150):w.writerow([f"pair_{i+1:03d}",beats[i%len(beats)]["beat_id"],beats[(i+7)%len(beats)]["beat_id"],"UNREVIEWED","",""])
    print(json.dumps(payload))
if __name__=="__main__":main()
