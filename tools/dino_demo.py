from __future__ import annotations
import cv2,numpy as np,torch
from pathlib import Path
from transformers import AutoImageProcessor,AutoModel
from sklearn.decomposition import PCA

def main():
    src=Path("Result/review/product_story_hardcut_v3.mp4");out=Path("Result/review");cap=cv2.VideoCapture(str(src));fps=cap.get(cv2.CAP_PROP_FPS);frames=[]
    for t in np.linspace(0,12,24):cap.set(cv2.CAP_PROP_POS_MSEC,float(t*1000));ok,f=cap.read();frames.append(f if ok else np.zeros((1080,1920,3),np.uint8))
    cap.release();device="cuda" if torch.cuda.is_available() else "cpu";processor=AutoImageProcessor.from_pretrained("facebook/dinov2-small",local_files_only=True);model=AutoModel.from_pretrained("facebook/dinov2-small",local_files_only=True).to(device).eval();tokens=[];cls=[]
    with torch.inference_mode():
        for f in frames:
            x=processor(images=cv2.cvtColor(f,cv2.COLOR_BGR2RGB),return_tensors="pt")["pixel_values"].to(device);o=model(pixel_values=x).last_hidden_state;cls.append(o[0,0].float().cpu().numpy());tokens.append(o[0,1:].float().cpu().numpy())
    all_tokens=np.concatenate(tokens);pca=PCA(3).fit(all_tokens);maps=[]
    for tok in tokens:
        z=pca.transform(tok);z=(z-z.min(0))/(np.ptp(z,axis=0)+1e-8);side=int(np.sqrt(len(z)));maps.append(cv2.resize((z.reshape(side,side,3)*255).astype(np.uint8),(1920,1080)))
    def write(name,imgs):
        w=cv2.VideoWriter(str(out/name),cv2.VideoWriter_fourcc(*"mp4v"),2,(1920,1080));[w.write(x) for x in imgs];w.release()
    write("dinov2_patch_pca_demo.mp4",maps)
    ref=tokens[0][len(tokens[0])//2];corr=[]
    for f,tok in zip(frames,tokens):
        s=tok@ref/(np.linalg.norm(tok,axis=1)*np.linalg.norm(ref)+1e-8);side=int(np.sqrt(len(s)));heat=cv2.applyColorMap(cv2.resize(((s-s.min())/(np.ptp(s)+1e-8)*255).astype(np.uint8).reshape(side,side),(1920,1080)),cv2.COLORMAP_TURBO);corr.append(cv2.addWeighted(f,.55,heat,.45,0))
    write("dinov2_correspondence_demo.mp4",corr)
    novelty=[0.]+[float(1-a@b/(np.linalg.norm(a)*np.linalg.norm(b)+1e-8)) for a,b in zip(cls,cls[1:])];nov=[]
    for f,n in zip(frames,novelty):g=f.copy();cv2.rectangle(g,(0,0),(int(1920*min(1,max(0,n*5))),50),(0,0,255),-1);cv2.putText(g,f"DINO novelty {n:.3f}",(20,95),cv2.FONT_HERSHEY_SIMPLEX,1,(255,255,255),2);nov.append(g)
    write("dinov2_novelty_demo.mp4",nov);print(f"frames={len(frames)} patch_maps={len(maps)} correspondence_pairs={len(corr)-1}")
if __name__=="__main__":main()
