"""Validated numerical forests evaluated in vectorized NumPy batches."""
from .cascade_retrieval import NumericalTrees


class FastNumericalTrees(NumericalTrees):
    def __init__(self,config,*,feature_count):
        super().__init__(config,feature_count=feature_count)
        import numpy as np
        nodes=[];roots=[];self.depth=0
        def flatten(node,depth):
            position=len(nodes);nodes.append(None);self.depth=max(self.depth,depth)
            if 'leaf_value' in node:nodes[position]=(-1,0.,position,position,node['leaf_value'])
            else:
                left=flatten(node['left_child'],depth+1);right=flatten(node['right_child'],depth+1)
                nodes[position]=(node['split_feature'],node['threshold'],left,right,0.)
            return position
        for tree in self.trees:roots.append(flatten(tree,0))
        self.roots=np.asarray(roots,dtype=np.int32)
        self.features=np.asarray([n[0] for n in nodes],dtype=np.int32)
        self.thresholds=np.asarray([n[1] for n in nodes],dtype=np.float64)
        self.left=np.asarray([n[2] for n in nodes],dtype=np.int32)
        self.right=np.asarray([n[3] for n in nodes],dtype=np.int32)
        self.values=np.asarray([n[4] for n in nodes],dtype=np.float64)

    def predict(self,features):
        import numpy as np
        x=np.asarray(features,dtype=np.float64)
        if x.ndim!=2 or x.shape[1]!=self.feature_count or not np.isfinite(x).all():raise ValueError('invalid tree features')
        result=np.empty(len(x),dtype=np.float64)
        for start in range(0,len(x),256):
            chunk=x[start:start+256];node=np.broadcast_to(self.roots,(len(chunk),len(self.roots))).copy()
            rows=np.arange(len(chunk))[:,None]
            for _ in range(self.depth):
                feature=self.features[node]
                left=chunk[rows,np.maximum(feature,0)]<=self.thresholds[node]
                node=np.where(left,self.left[node],self.right[node])
            result[start:start+len(chunk)]=self.values[node].sum(axis=1)
        return result
