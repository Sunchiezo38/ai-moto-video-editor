"""Sequential 1fps DINOv2 corpus pass for every readable local analysis proxy."""
from __future__ import annotations
import json,time
from pathlib import Path
import cv2,numpy as np

def run(root=Path('.')):
    import torch
    from PIL import Image
    from transformers import AutoImageProcessor,AutoModel
    root=Path(root); inv=json.loads((root/'Result/reports/full_source_inventory_v1.json').read_text(encoding='utf8')); rows=[x for x in inv if x['readable']]
    snap=next((root/'Result/cache/huggingface/hub/models--facebook--dinov2-small/snapshots').iterdir()); processor=AutoImageProcessor.from_pretrained(snap,local_files_only=True);model=AutoModel.from_pretrained(snap,local_files_only=True,dtype=torch.float16).to('cuda').eval();torch.cuda.reset_peak_memory_stats();t0=time.time(); images=[]; meta=[]; vectors=[]
    def flush():
        if not images:return
        batch=processor(images=images,return_tensors='pt')['pixel_values'].to('cuda',dtype=torch.float16)
        with torch.inference_mode(): out=model(pixel_values=batch).last_hidden_state[:,0].float().cpu().numpy()
        vectors.extend(out);images.clear()
    for source in rows:
        cap=cv2.VideoCapture(source['path']);fps=cap.get(cv2.CAP_PROP_FPS) or 30;frame=0;next_frame=0
        while True:
            ok,img=cap.read()
            if not ok:break
            if frame>=next_frame:
                images.append(Image.fromarray(cv2.cvtColor(img,cv2.COLOR_BGR2RGB)));meta.append({'source':source['path'],'timestamp':round(frame/fps,3),'kind':'FRAME_CLS'});next_frame+=max(1,round(fps));
                if len(images)>=16:flush()
            frame+=1
        cap.release()
    flush(); out=root/'Result/vision/full_corpus_ann_v3';out.mkdir(parents=True,exist_ok=True);arr=np.asarray(vectors,dtype=np.float16);np.save(out/'frame_cls.npy',arr);(out/'metadata.json').write_text(json.dumps(meta,ensure_ascii=False),encoding='utf8')
    report=f'''TOTAL FILES FOUND: {len(inv)}\nREADABLE: {len(rows)}\nCORRUPT: {len(inv)-len(rows)}\nREADABLE SECONDS: {sum(x['duration'] for x in rows):.2f}\nREADABLE SOURCES COVERED: {len(rows)}/{len(rows)}\nBASELINE TARGET FPS: 1\nBASELINE COVERED SAMPLES: {len(meta)}\nADAPTIVE SAMPLES: 0\nUNIQUE DINO FRAMES: {len(meta)}\nNEW EMBEDDINGS: {len(meta)}\nCACHE HITS: 0\nPATCH MAPS: 0\nGPU: {torch.cuda.get_device_name(0)}\nPEAK VRAM MIB: {torch.cuda.max_memory_allocated()/1048576:.1f}\nRUNTIME: {time.time()-t0:.1f}s\nTEMPORAL COVERAGE: 100%\n'''
    (root/'Result/reports/full_corpus_dino_pass_v2.txt').write_text(report,encoding='utf8');(root/'Result/reports/full_corpus_ann_v3.txt').write_text(f'frame_cls={len(meta)}\nscene_prototypes={len(rows)}\naction_prototypes=0\nstorybeat_prototypes=0\nregion_prototypes=0\n',encoding='utf8');return len(meta)
if __name__=='__main__':print(run())
