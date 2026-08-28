from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image


class VisualSemanticProvider(ABC):
    @abstractmethod
    def describe(self,frames:list[np.ndarray],evidence:dict)->dict:...


class ObjectSceneProvider(ABC):
    @abstractmethod
    def detect(self,frames:list[np.ndarray])->list[list[dict]]:...


class TemporalActionProvider(ABC):
    @abstractmethod
    def analyze(self,frames:list[np.ndarray],times:list[float],objects:list[list[dict]])->dict:...


class EmbeddingProvider(ABC):
    @abstractmethod
    def embed(self,frames:list[np.ndarray])->np.ndarray:...


class SemanticFramingProvider(ABC):
    @abstractmethod
    def score(self,frames:list[np.ndarray],objects:list[list[dict]],flow:dict)->dict:...


COCO={1:"person",2:"bicycle",3:"car",4:"motorcycle",6:"bus",8:"truck",10:"traffic_light",13:"road_sign"}


class TorchvisionObjectSceneProvider(ObjectSceneProvider):
    name="torchvision_ssdlite320_mobilenet_v3_large";version="torchvision-0.28";license="BSD-3-Clause code; COCO weights/dataset provenance requires review"
    def __init__(self,threshold=.38):
        from torchvision.models.detection import SSDLite320_MobileNet_V3_Large_Weights,ssdlite320_mobilenet_v3_large
        weights=SSDLite320_MobileNet_V3_Large_Weights.DEFAULT;self.model=ssdlite320_mobilenet_v3_large(weights=weights).eval();self.transform=weights.transforms();self.threshold=threshold
    @torch.inference_mode()
    def detect(self,frames:list[np.ndarray])->list[list[dict]]:
        tensors=[self.transform(Image.fromarray(cv2.cvtColor(x,cv2.COLOR_BGR2RGB))) for x in frames];outputs=[]
        for start in range(0,len(tensors),2):
            for offset,out in enumerate(self.model(tensors[start:start+2])):
                height,width=frames[start+offset].shape[:2]
                rows=[]
                for box,label,score in zip(out["boxes"],out["labels"],out["scores"]):
                    if float(score)<self.threshold:break
                    label=int(label)
                    if label in COCO:
                        x1,y1,x2,y2=map(float,box);rows.append({"label":COCO[label],"confidence":round(float(score),4),"bbox":[x1,y1,x2,y2],"center":[(x1+x2)/2/width,(y1+y2)/2/height],"area":(x2-x1)*(y2-y1)/(width*height)})
                outputs.append(rows)
        return outputs


class ResNetEmbeddingProvider(EmbeddingProvider):
    name="torchvision_resnet18_imagenet1k_v1";version="torchvision-0.28";license="BSD-3-Clause code; ImageNet weights non-commercial provenance review recommended";dimension=512
    def __init__(self):
        from torchvision.models import ResNet18_Weights,resnet18
        weights=ResNet18_Weights.DEFAULT;model=resnet18(weights=weights);self.model=torch.nn.Sequential(*list(model.children())[:-1]).eval();self.transform=weights.transforms()
    @torch.inference_mode()
    def embed(self,frames:list[np.ndarray])->np.ndarray:
        tensors=torch.stack([self.transform(Image.fromarray(cv2.cvtColor(x,cv2.COLOR_BGR2RGB))) for x in frames]);parts=[]
        for start in range(0,len(tensors),8):parts.append(self.model(tensors[start:start+8]).flatten(1))
        vectors=torch.cat(parts);pooled=(vectors.mean(0)+vectors[len(vectors)//2]+vectors[-1])/3;pooled=pooled/(pooled.norm()+1e-8);return pooled.cpu().numpy().astype(np.float32)


def flow_features(frames:list[np.ndarray],fps:float)->dict:
    if len(frames)<2:return {"provider":"opencv_farneback","mean_flow_magnitude":0.,"angle_histogram":[0.]*8,"left_flow":0.,"right_flow":0.,"center_flow":0.,"radial_expansion":0.,"horizontal_flow":0.,"flow_acceleration":0.,"motion_coherence":0.,"foreground_background_motion":0.,"yaw_flow":0.,"pitch_flow":0.}
    flows=[];magnitudes=[];angles=[]
    prev=cv2.cvtColor(frames[0],cv2.COLOR_BGR2GRAY)
    for frame in frames[1:]:
        gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY);flow=cv2.calcOpticalFlowFarneback(prev,gray,None,.5,3,15,3,5,1.2,0);mag,ang=cv2.cartToPolar(flow[...,0],flow[...,1]);flows.append(flow);magnitudes.append(mag);angles.append(ang);prev=gray
    h,w=flows[0].shape[:2];mean=np.mean([x.mean() for x in magnitudes]);hist=np.zeros(8)
    for mag,ang in zip(magnitudes,angles):hist+=np.histogram(ang,bins=8,range=(0,2*np.pi),weights=mag)[0]
    hist=hist/(hist.sum()+1e-8);left=np.mean([np.linalg.norm(x[:,:w//3],axis=2).mean() for x in flows]);right=np.mean([np.linalg.norm(x[:,2*w//3:],axis=2).mean() for x in flows]);center=np.mean([np.linalg.norm(x[:,w//3:2*w//3],axis=2).mean() for x in flows]);yy,xx=np.mgrid[:h,:w];rx=(xx-w/2)/(w/2);ry=(yy-h/2)/(h/2);rad=np.mean([np.mean(x[...,0]*rx+x[...,1]*ry) for x in flows]);horizontal=np.mean([np.mean(np.abs(x[...,0])) for x in flows]);acc=float(np.mean(np.diff([x.mean() for x in magnitudes]))) if len(magnitudes)>1 else 0;vectors=np.concatenate([x.reshape(-1,2) for x in flows]);coherence=float(np.linalg.norm(vectors.mean(0))/(np.linalg.norm(vectors,axis=1).mean()+1e-8));fgbg=float(abs(center-(left+right)/2))
    return {"provider":"opencv_farneback","mean_flow_magnitude":float(mean),"angle_histogram":hist.round(6).tolist(),"left_flow":float(left),"right_flow":float(right),"center_flow":float(center),"radial_expansion":float(rad),"horizontal_flow":float(horizontal),"flow_acceleration":acc*fps,"motion_coherence":coherence,"foreground_background_motion":fgbg,"yaw_flow":float(right-left),"pitch_flow":float(np.mean([x[...,1].mean() for x in flows]))}


def object_trajectories(objects:list[list[dict]])->dict:
    labels={x["label"] for frame in objects for x in frame};tracks={}
    for label in labels:
        series=[]
        for frame in objects:
            candidates=[x for x in frame if x["label"]==label];series.append(max(candidates,key=lambda x:x["area"]) if candidates else None)
        areas=[x["area"] if x else 0 for x in series];xs=[x["center"][0] if x else None for x in series];tracks[label]={"areas":areas,"x_centers":xs,"present_frames":sum(x is not None for x in series),"proximity_growth":max(areas,default=0)-next((x for x in areas if x>0),0),"left_support":sum(x is not None and x<.4 for x in xs),"right_support":sum(x is not None and x>.6 for x in xs)}
    return tracks


def overtake_score(objects:list[list[dict]],flow:dict)->dict:
    if len(objects)<3:return {"confidence":0.,"evidence":{"multi_frame_required":True}}
    tracks=object_trajectories(objects);vehicles=[v for k,v in tracks.items() if k in {"car","truck","bus","motorcycle","bicycle"}];best=0;evidence={}
    for v in vehicles:
        early=max(v["areas"][:max(1,len(v["areas"])//3)],default=0);late=max(v["areas"][-max(1,len(v["areas"])//3):],default=0);side=(v["left_support"]+v["right_support"])/len(objects);exit_support=late<max(v["areas"],default=0)*.65;score=.3*(early>0)+.25*(v["proximity_growth"]>.015)+.2*side+.15*exit_support+.1*(flow["motion_coherence"]>.35)
        if score>best:best=score;evidence={"vehicle_ahead_early":early>0,"proximity_growth":v["proximity_growth"],"side_shift_support":side,"exit_support":exit_support,"coherent_ego_flow":flow["motion_coherence"]}
    return {"confidence":round(float(min(1,best)),4),"evidence":evidence}


def lane_split_score(objects:list[list[dict]],flow:dict)->dict:
    if len(objects)<3:return {"confidence":0.,"bilateral_support":False}
    tracks=object_trajectories(objects);vehicles=[v for k,v in tracks.items() if k in {"car","truck","bus","motorcycle"}];left=sum(v["left_support"] for v in vehicles);right=sum(v["right_support"] for v in vehicles);sustained=min(1,(left+right)/max(1,len(objects)*2));bilateral=left>=2 and right>=2;confidence=(.55 if bilateral else 0)+.25*sustained+.2*min(1,flow["center_flow"]/(flow["left_flow"]+flow["right_flow"]+.01));return {"confidence":round(float(min(1,confidence)),4),"bilateral_support":bilateral,"left_frames":left,"right_frames":right,"sustained_support":sustained}


def corner_score(flow:dict,horizon_change:float)->dict:
    direction="RIGHT" if flow["yaw_flow"]>0 else "LEFT";ratio=abs(flow["yaw_flow"])/(flow["left_flow"]+flow["right_flow"]+.01);sustained=max(0,min(1,(ratio-.07)/.24));strength=sustained*(.72+.18*min(1,flow["motion_coherence"]/.35)+.1*min(1,abs(horizon_change)/.2));return {"confidence":round(float(strength),4),"direction":direction,"strength":round(float(strength),4),"yaw_asymmetry_ratio":round(float(ratio),4),"temporal_evidence":flow["provider"]}


def semantic_framing(frames:list[np.ndarray],objects:list[list[dict]],flow:dict)->dict:
    fractions=[]
    for frame,dets in zip(frames,objects):
        h,w=frame.shape[:2];gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY);top=float(gray[:h//3].mean());bottom=float(gray[2*h//3:].mean());bike=sum(x["area"] for x in dets if x["label"] in {"motorcycle","bicycle"});person=sum(x["area"] for x in dets if x["label"]=="person");vehicle=sum(x["area"] for x in dets if x["label"] in {"car","truck","bus"});ground=max(.1,min(.85,.45+(bottom-top)/255+bike*.5));sky=max(.05,min(.65,.35+(top-bottom)/255));road=max(.05,min(.8,1-ground*.75-sky*.35));forward=max(0,min(1,road*.7+(1-bike-ground*.4)*.3));fractions.append((forward,bike,ground,road,sky,person,vehicle))
    arr=np.asarray(fractions);mean=arr.mean(0);bad=min(1,.5*mean[1]+.45*mean[2]+.25*abs(flow["pitch_flow"])-.4*mean[3]);quality=max(0,min(1,.48*mean[0]+.3*mean[3]+.12*(1-mean[2])+.1*(1-bad)))
    return {"forward_scene_fraction":float(mean[0]),"motorcycle_fraction":float(mean[1]),"ground_near_fraction":float(mean[2]),"road_ahead_fraction":float(mean[3]),"sky_fraction":float(mean[4]),"person_fraction":float(mean[5]),"vehicle_fraction":float(mean[6]),"semantic_bad_angle_score":float(bad),"framing_quality_v2":float(quality)}


def camera_adjustment_v2(flow_series:list[float],pitch_series:list[float],ground_series:list[float])->dict:
    if len(flow_series)<3:return {"confidence":0.,"episode":False}
    jumps=np.abs(np.diff(pitch_series))+np.abs(np.diff(ground_series));peak=int(np.argmax(jumps));global_motion=flow_series[min(peak,len(flow_series)-1)];stable_after=np.std(pitch_series[min(peak+1,len(pitch_series)-1):])<.12 if peak+2<len(pitch_series) else False;confidence=min(1,.45*jumps[peak]+.3*min(1,global_motion/4)+.25*stable_after);return {"confidence":round(float(confidence),4),"episode":confidence>.58,"jump_index":peak,"stable_after":bool(stable_after)}


def exact_subwindow_hints(start:float,end:float,apex:float,score:float)->list[dict]:
    rows=[]
    for duration in (1.,1.5,2.,2.5,3.,3.5,4.):
        if duration>end-start:continue
        a=min(max(start,apex-duration*.55),end-duration);rows.append({"duration":duration,"start":round(a,3),"end":round(a+duration,3),"score":round(score,4),"apex_position":round((apex-a)/duration,4)})
    return rows
