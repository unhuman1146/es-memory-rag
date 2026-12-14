"""Multilingual candidate experts and bounded query-focused reranking text."""
import math
import re
from .cascade_retrieval import CascadeMemoryIndex,CANDIDATE_FEATURES
from .learned_retrieval import tokenize

EXPERT_FEATURES=CANDIDATE_FEATURES+('query_cjk_fraction','query_latin_fraction','document_char_log',
    'corpus_char_log','corpus_size_log','speaker_diversity','chronological','kind_profile',
    'kind_relationship','kind_event','kind_dialogue','legacy_score')


class ExpertMemoryIndex(CascadeMemoryIndex):
    def __init__(self,*args,legacy=None,**kwargs):
        super().__init__(*args,**kwargs)
        self.legacy=legacy
        self._windows={}

    def expert_candidates(self,query,*,allowed=None,query_vector=None):
        import numpy as np
        c=self.candidates(query,allowed=allowed,query_vector=query_vector)
        if not c['indices']:
            c['expert_features']=np.empty((0,len(EXPERT_FEATURES)));c['legacy_scores']=np.empty(0);return c
        permitted=list(range(len(self.documents))) if allowed is None else list(allowed)
        docs=[self.documents[i] for i in permitted]
        # Every corpus summary uses only the authorized/time-filtered view.
        typical=float(np.median([len(d['text']) for d in docs]));n=max(len(docs),1)
        diversity=len({d.get('metadata',{}).get('speaker','') for d in docs})/n
        cjk=len(re.findall(r'[\u4e00-\u9fff]',query))/max(len(query),1)
        latin=len(re.findall('[A-Za-z]',query))/max(len(query),1)
        legacy=self.legacy.predict(c['features']) if self.legacy else np.zeros(len(c['indices']))
        extra=[]
        for j,i in enumerate(c['indices']):
            d=self.documents[i];meta=d.get('metadata',{});kind=meta.get('kind','')
            extra.append([cjk,latin,math.log1p(len(d['text']))/10,math.log1p(typical)/10,
                math.log1p(n)/10,diversity,float(meta.get('chronological',True)),
                float(kind=='profile'),float(kind=='relationship'),float(kind=='event'),float(kind=='dialogue'),float(legacy[j])])
        c['expert_features']=np.concatenate([c['features'],np.asarray(extra)],axis=1)
        c['legacy_scores']=legacy
        return c

    def rerank_text(self,index,query):
        """Use an authorized document's best lexical window when it is long.

        The fixed neural baseline uses this exact same preprocessing. Neither
        answers, anchors, relevance labels nor neighboring documents are inputs.
        """
        text=self.documents[index]['text']
        cjk=len(re.findall(r'[\u4e00-\u9fff]',text))/max(len(text),1)
        width=600 if cjk>.25 else 1800
        if len(text)<=width:return text
        if index not in self._windows:
            starts=list(range(0,max(1,len(text)-width+1),width//2))
            if starts[-1]!=len(text)-width:starts.append(len(text)-width)
            # Full coverage, bounded by ingestion/document limits in the host.
            self._windows[index]=[(text[s:s+width],set(tokenize(text[s:s+width]))) for s in starts]
        words=set(tokenize(query));windows=self._windows[index]
        chosen=max(range(len(windows)),key=lambda j:(len(words&windows[j][1]),-j))
        header=text.split('\n',1)[0][:80]
        return header+'\n'+windows[chosen][0]

    def close(self):
        self._windows={}
        super().close()
