from __future__ import annotations
from dataclasses import dataclass,field,asdict
from typing import Protocol

@dataclass
class StoryClaim:
    claim_text:str;evidence_ids:list[str];confidence:float
    def validate(self):
        if not self.evidence_ids:raise ValueError("Unsupported story claim")

@dataclass
class ShortStoryBlueprint:
    concept:str;hook:StoryClaim;beats:list[StoryClaim];payoff:StoryClaim|None;target_duration:float;score:float=0.;critic_revisions:list[str]=field(default_factory=list)

class NarrativeReasonerProvider(Protocol):
    def generate(self,evidence:list[dict],count:int)->list[ShortStoryBlueprint]:...

class DeterministicNarrativeReasoner:
    archetypes=("ONE_COMPLETE_ORDER","TWO_ORDER_MONTAGE","BEST_OVERTAKES_WITH_STORY","TRAFFIC_RUN","BEAUTIFUL_RIDE","FROM_PICKUP_TO_PAYOFF","FASTEST_DELIVERY","CHAOTIC_SHIFT")
    def generate(self,evidence,count=16):
        valid=[e for e in evidence if e.get("evidence_ids")]
        if not valid:return []
        out=[]
        for i in range(count):
            a=self.archetypes[i%len(self.archetypes)];hook=StoryClaim(f"Hook: {valid[i%len(valid)].get('summary',a)}",valid[i%len(valid)]["evidence_ids"],float(valid[i%len(valid)].get("confidence",.5)));pay=valid[-1];bp=ShortStoryBlueprint(a,hook,[StoryClaim(x.get("summary","event"),x["evidence_ids"],x.get("confidence",.5)) for x in valid[:8]],StoryClaim(pay.get("summary","payoff"),pay["evidence_ids"],pay.get("confidence",.5)),30.);bp.score=self.score(bp);out.append(bp)
        return out
    def score(self,b):return round(.2*min(1,len(b.beats)/6)+.3*b.hook.confidence+.3*(b.payoff.confidence if b.payoff else 0)+.2,4)

class UltraStoryDirector:
    def __init__(self,reasoner=None):self.reasoner=reasoner or DeterministicNarrativeReasoner()
    def direct(self,evidence,count=16,critic_rounds=3):
        plans=self.reasoner.generate(evidence,count)
        for p in plans:
            p.hook.validate();[x.validate() for x in p.beats];p.payoff.validate() if p.payoff else None
            for r in range(critic_rounds):p.critic_revisions.append(f"round {r+1}: remove routine and preserve evidence")
        return max(plans,key=lambda x:x.score) if plans else None,plans
    def compress(self,blueprint,durations=(60,45,30,15)):
        out=[]
        for d in durations:
            keep=max(2,min(len(blueprint.beats),round(d/5)));out.append(ShortStoryBlueprint(blueprint.concept,blueprint.hook,blueprint.beats[:keep],blueprint.payoff,d,blueprint.score))
        return out

def value_per_second(story_information,visual_information,action_information,music_information,duration):return (story_information+visual_information+action_information+music_information)/max(.001,duration)
