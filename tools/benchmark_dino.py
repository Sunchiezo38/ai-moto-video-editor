from __future__ import annotations
import time,torch
from transformers import AutoModel

def main():
    device="cuda" if torch.cuda.is_available() else "cpu";model_name="facebook/dinov2-small";model=AutoModel.from_pretrained(model_name,local_files_only=True).to(device).eval();rows=[]
    for resolution in (224,392,518):
        x=torch.randn(1,3,resolution,resolution,device=device);torch.cuda.reset_peak_memory_stats() if device=="cuda" else None
        try:
            with torch.inference_mode(),torch.autocast(device_type="cuda",dtype=torch.float16,enabled=device=="cuda"):
                for _ in range(2):model(pixel_values=x)
                torch.cuda.synchronize() if device=="cuda" else None;t=time.perf_counter()
                for _ in range(8):o=model(pixel_values=x)
                torch.cuda.synchronize() if device=="cuda" else None
            elapsed=time.perf_counter()-t;rows.append((resolution,8/elapsed,o.last_hidden_state.shape[1]-1,torch.cuda.max_memory_allocated()/2**20 if device=="cuda" else 0,"OK"))
        except torch.cuda.OutOfMemoryError:rows.append((resolution,0,0,0,"OOM"));torch.cuda.empty_cache()
    print(f"model={model_name} device={device} gpu={torch.cuda.get_device_name(0) if device=='cuda' else 'none'}")
    for r in rows:print(f"resolution={r[0]} fps={r[1]:.3f} patch_tokens={r[2]} peak_vram_mib={r[3]:.1f} status={r[4]}")
if __name__=="__main__":main()
