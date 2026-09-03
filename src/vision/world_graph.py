from __future__ import annotations
from dataclasses import dataclass,field,asdict
@dataclass
class VisualNode:id:str;kind:str;timestamp:float;evidence:list[str]=field(default_factory=list)
@dataclass
class VisualEdge:source:str;target:str;kind:str;confidence:float;timestamps:list[float];evidence:list[str]=field(default_factory=list)
class VisualWorldGraph:
    def __init__(self):self.nodes={};self.edges=[]
    def add_node(self,node):self.nodes[node.id]=node
    def add_edge(self,edge):
        if edge.source not in self.nodes or edge.target not in self.nodes:raise ValueError("edge endpoints missing")
        self.edges.append(edge)
    def to_dict(self):return {"nodes":[asdict(x) for x in self.nodes.values()],"edges":[asdict(x) for x in self.edges]}
