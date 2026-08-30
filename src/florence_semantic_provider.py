from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


TARGETS={"car","truck","bus","motorcycle","bicycle","person","road","traffic light","road sign","building","storefront","bag","package","door"}
SYNONYMS={"man":"person","woman":"person","boy":"person","girl":"person","people":"person","motorbike":"motorcycle","automobile":"car","shop":"storefront"}


def require_real_cuda(torch_module)->str:
    if not torch_module.cuda.is_available():
        raise RuntimeError("GPU provider refused: torch.cuda.is_available() is False")
    name=torch_module.cuda.get_device_name(0)
    probe=torch_module.ones(1,device="cuda")*2
    if probe.device.type!="cuda" or float(probe.item())!=2:raise RuntimeError("GPU provider refused: CUDA probe failed")
    return name


@dataclass
class FrameSemanticEvidence:
    timestamp:float
    caption:str
    objects:list[dict]
    scene_tags:list[str]
    provider:str="microsoft/Florence-2-base"


class Florence2SemanticProvider:
    model_id="florence-community/Florence-2-base"
    weights_license="MIT"
    code_license="Apache-2.0 Transformers native implementation; MIT converted official checkpoint"
    trust_remote_code=False
    def __init__(self,model_id:str|None=None):
        import torch
        from transformers import AutoProcessor,Florence2ForConditionalGeneration
        self.torch=torch;self.device=require_real_cuda(torch);self.model_id=model_id or self.model_id
        self.processor=AutoProcessor.from_pretrained(self.model_id,trust_remote_code=False)
        self.model=Florence2ForConditionalGeneration.from_pretrained(self.model_id,dtype=torch.float16,trust_remote_code=False).to("cuda").eval()

    def _run(self,image:Image.Image,task:str,max_new_tokens=128)->tuple[str,Any]:
        inputs=self.processor(text=task,images=image,return_tensors="pt")
        inputs={k:v.to("cuda",dtype=self.torch.float16 if k=="pixel_values" else None) for k,v in inputs.items()}
        with self.torch.inference_mode():ids=self.model.generate(**inputs,max_new_tokens=max_new_tokens,num_beams=1,do_sample=False)
        raw=self.processor.batch_decode(ids,skip_special_tokens=False)[0]
        parsed=self.processor.post_process_generation(raw,task=task,image_size=image.size)
        return raw,parsed.get(task,parsed)

    def observe(self,image:Image.Image,timestamp:float)->FrameSemanticEvidence:
        _,caption=self._run(image,"<DETAILED_CAPTION>",96);_,det=self._run(image,"<OD>",192)
        objects=[]
        if isinstance(det,dict):
            labels=det.get("labels",[]);boxes=det.get("bboxes",det.get("boxes",[]));scores=det.get("scores",[None]*len(labels))
            for label,box,score in zip(labels,boxes,scores):
                normalized=str(label).lower().strip()
                for source,target in SYNONYMS.items():
                    if source in normalized:normalized=target;break
                if any(x in normalized for x in TARGETS):
                    w,h=image.size;x1,y1,x2,y2=map(float,box);objects.append({"label":normalized,"bbox_norm":[round(x1/w,5),round(y1/h,5),round(x2/w,5),round(y2/h,5)],"score":None if score is None else round(float(score),4),"grounded":True})
        text=caption if isinstance(caption,str) else json.dumps(caption,ensure_ascii=False);low=text.lower();tags=[x for x in ("road","city","building","store","indoor","person","motorcycle","car","truck","landscape","sky","mountain","door","bag") if x in low]
        return FrameSemanticEvidence(round(timestamp,3),text,objects,tags)

    @property
    def peak_vram_mib(self)->float:return round(self.torch.cuda.max_memory_allocated()/1048576,1)


def semantic_conflict(frames:list[dict])->float:
    if len(frames)<2:return 1.
    sets=[set(x.get("scene_tags",[])) for x in frames];union=set().union(*sets)
    if not union:return .5
    support=[sum(tag in row for row in sets)/len(sets) for tag in union]
    return round(float(1-np.mean(support)),4)


class DinoV2EmbeddingProvider:
    model_id="facebook/dinov2-small";license="Apache-2.0";dimension=384
    def __init__(self):
        import torch
        from transformers import AutoImageProcessor,AutoModel
        require_real_cuda(torch);self.torch=torch;self.processor=AutoImageProcessor.from_pretrained(self.model_id);self.model=AutoModel.from_pretrained(self.model_id,dtype=torch.float16).to("cuda").eval()
    def embed(self,images:list[Image.Image])->np.ndarray:
        batch=self.processor(images=images,return_tensors="pt")["pixel_values"].to("cuda",dtype=self.torch.float16);parts=[]
        with self.torch.inference_mode():
            for start in range(0,len(batch),8):parts.append(self.model(pixel_values=batch[start:start+8]).last_hidden_state[:,0].float())
        vectors=self.torch.cat(parts);pooled=vectors.mean(0);pooled/=pooled.norm()+1e-8;return pooled.cpu().numpy().astype(np.float32)
