from __future__ import annotations
from dataclasses import dataclass,field,asdict
from pathlib import Path
import hashlib,json,numpy as np

@dataclass
class DinoFrameFeatures:
    source_fingerprint:str;timestamp:float;model_name:str;resolution:int;grid_shape:tuple[int,int]
    cls_embedding:np.ndarray;mean_patch_embedding:np.ndarray;patch_tokens:np.ndarray;preprocess_hash:str;dtype:str="float16"
    def save(self,path:Path):
        path.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(path,cls=self.cls_embedding.astype(self.dtype),mean=self.mean_patch_embedding.astype(self.dtype),patch=self.patch_tokens.astype(self.dtype),meta=json.dumps({k:v for k,v in asdict(self).items() if not isinstance(v,np.ndarray)}))
    @classmethod
    def load(cls,path:Path):
        z=np.load(path);m=json.loads(str(z["meta"]));m["grid_shape"]=tuple(m["grid_shape"]);return cls(**m,cls_embedding=z["cls"],mean_patch_embedding=z["mean"],patch_tokens=z["patch"])

class DinoPatchMap:
    def __init__(self,features:DinoFrameFeatures):self.features=features;self.grid=features.patch_tokens.reshape(*features.grid_shape,-1).astype(np.float32)
    def similarity_map(self,prototype:np.ndarray):
        p=prototype.astype(np.float32);g=self.grid;return np.sum(g*p,axis=-1)/(np.linalg.norm(g,axis=-1)*np.linalg.norm(p)+1e-8)
    def region_average(self,y0,x0,y1,x1):return self.grid[y0:y1,x0:x1].mean(axis=(0,1))
    def nearest_patch(self,prototype):
        s=self.similarity_map(prototype);idx=np.unravel_index(np.argmax(s),s.shape);return idx,float(s[idx])

def patch_correspondence(a:DinoPatchMap,b:DinoPatchMap,spatial_radius:int=3):
    pairs=[]
    for y in range(a.grid.shape[0]):
        for x in range(a.grid.shape[1]):
            y0,y1=max(0,y-spatial_radius),min(b.grid.shape[0],y+spatial_radius+1);x0,x1=max(0,x-spatial_radius),min(b.grid.shape[1],x+spatial_radius+1);sub=b.grid[y0:y1,x0:x1];q=a.grid[y,x];s=np.sum(sub*q,axis=-1)/(np.linalg.norm(sub,axis=-1)*np.linalg.norm(q)+1e-8);iy,ix=np.unravel_index(np.argmax(s),s.shape);pairs.append(((y,x),(y0+iy,x0+ix),float(s[iy,ix])))
    return pairs

@dataclass
class VisualRegionTrack:
    track_id:str;frame_spans:list[tuple[float,float]]=field(default_factory=list);patch_prototypes:list[list[float]]=field(default_factory=list);bounding_regions:list[tuple[float,float,float,float]]=field(default_factory=list);motion_trajectory:list[tuple[float,float]]=field(default_factory=list);semantic_label_candidates:list[str]=field(default_factory=list);semantic_confidence:float=0.;appearance_stability:float=0.;occlusion_state:str="VISIBLE";first_seen:float=0.;last_seen:float=0.

class VisualMemoryIndex:
    def __init__(self):self.ids=[];self.vectors=[];self.metadata=[]
    def add(self,id,vector,metadata=None):self.ids.append(id);self.vectors.append(np.asarray(vector,dtype=np.float32));self.metadata.append(metadata or {})
    def query(self,vector,k=5):
        if not self.vectors:return []
        m=np.stack(self.vectors);q=np.asarray(vector,dtype=np.float32);s=m@q/(np.linalg.norm(m,axis=1)*np.linalg.norm(q)+1e-8);order=np.argsort(-s)[:k];return [(self.ids[i],float(s[i]),self.metadata[i]) for i in order]
    def novelty(self,vector,k=3):return 1-max((x[1] for x in self.query(vector,k)),default=0.)

def visual_scene_change(a:DinoFrameFeatures,b:DinoFrameFeatures,luma_delta=0.,flow_discontinuity=0.):
    x,y=a.cls_embedding.astype(float),b.cls_embedding.astype(float);cos=float(x@y/(np.linalg.norm(x)*np.linalg.norm(y)+1e-8));patch=float(np.linalg.norm(a.mean_patch_embedding.astype(float)-b.mean_patch_embedding.astype(float)));return max(0.,min(1.,.55*(1-cos)+.25*min(1,patch)+.1*luma_delta+.1*flow_discontinuity))

class DinoFeatureCache:
    def __init__(self,root:Path):self.root=root
    def key(self,fingerprint,timestamp,model,resolution,layer_config,preprocess_hash):return hashlib.sha256(json.dumps([fingerprint,round(timestamp,4),model,resolution,layer_config,preprocess_hash],sort_keys=True).encode()).hexdigest()
    def path(self,*args):return self.root/(self.key(*args)+".npz")
