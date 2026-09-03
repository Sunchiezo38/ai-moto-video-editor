from __future__ import annotations
from dataclasses import dataclass
@dataclass
class CropState:center_x:float=.5;center_y:float=.5;width:float=.5625;height:float=1.;confidence:float=0.
class DinoCropTracker:
    def __init__(self,smoothing=.75):self.smoothing=smoothing;self.state=CropState()
    def update(self,detector_region=None,dino_region=None):
        region=detector_region or dino_region
        if region:
            x0,y0,x1,y1=region;cx=(x0+x1)/2;cy=(y0+y1)/2;self.state.center_x=self.smoothing*self.state.center_x+(1-self.smoothing)*cx;self.state.center_y=self.smoothing*self.state.center_y+(1-self.smoothing)*cy;self.state.confidence=min(1,self.state.confidence+.2)
        else:self.state.confidence=max(0,self.state.confidence-.1)
        return self.state
