from pathlib import Path
p=Path('D:/moyuan-next-20261116/moyuan-2.4.2/src/moyuan/adaptive_experts.py')
t=p.read_text(encoding='utf-8');start=t.index('        selected=route or self.experts.before_probe(row)');end=t.index("        return [{**self.documents[i]",start)
body=t[start:end].replace('self.experts.','self.')
body=body.replace("            if self.reranker is None:raise RuntimeError('trained reranker required')\n",'')
body=body.replace("            values=self.reranker.score(query,[self.rerank_text(i,query) for i in missing])","            values=score_pairs(missing)")
body=body.replace("        self.last_trace=",'        trace=')
method='    def rank(self,row,score_pairs,*,route=None):\n'+body+'        return indices,trace\n\n\n'
replacement="        def score_pairs(indices):\n            if self.reranker is None:raise RuntimeError('trained reranker required')\n            return self.reranker.score(query,[self.rerank_text(i,query) for i in indices])\n        indices,self.last_trace=self.experts.rank(row,score_pairs,route=route)\n"
t=t[:start]+replacement+t[end:]
t=t.replace('\n\nclass AdaptiveExpertIndex', '\n\n'+method+'class AdaptiveExpertIndex')
p.write_text(t,encoding='utf-8')
