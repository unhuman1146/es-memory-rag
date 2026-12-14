"""Explicit local Qwen3 embedding/reranking; lazy optional GPU dependencies.

Weights must already be present on disk. There is no implicit model download,
remote code execution, provider API, or fallback to a random/hash encoder.
"""
from collections import OrderedDict
import hashlib
import math
from pathlib import Path
import threading


MEMORY_INSTRUCTION = ('Retrieve past conversational evidence useful for the current request. '
                      'Distinguish people, preferences, events, and updated facts.')


class ModelError(RuntimeError):
    pass


class Qwen3Embedding:
    def __init__(self, model_path, *, device='cpu', batch_size=32, max_length=512,
                 instruction=MEMORY_INSTRUCTION, cache_entries=10000):
        self.path=Path(model_path).resolve()
        if not (self.path/'config.json').is_file():raise ValueError('local model directory required')
        if type(batch_size) is not int or batch_size<1:raise ValueError('positive batch size required')
        if type(max_length) is not int or not 32<=max_length<=32768:raise ValueError('invalid max_length')
        self.device,self.batch_size,self.max_length=device,batch_size,max_length
        self.instruction,self.cache_entries=instruction,max(0,int(cache_entries))
        self._model=self._tokenizer=None
        self._cache=OrderedDict()
        self._lock=threading.RLock()

    def _load(self):
        if self._model is not None:return
        import torch
        from transformers import AutoModel,AutoTokenizer
        self._tokenizer=AutoTokenizer.from_pretrained(str(self.path),local_files_only=True,
                                                      trust_remote_code=False,padding_side='left')
        dtype=torch.bfloat16 if self.device.startswith('cuda') else torch.float32
        self._model=AutoModel.from_pretrained(str(self.path),local_files_only=True,
            trust_remote_code=False,dtype=dtype,attn_implementation='sdpa').to(self.device).eval()

    def encode(self, texts, *, query=False):
        import numpy as np
        texts=list(texts)
        if not texts:return np.zeros((0,1024),dtype=np.float32)
        if any(not isinstance(t,str) for t in texts):raise TypeError('texts must be strings')
        prepared=[f'Instruct: {self.instruction}\nQuery: {t}' if query else t for t in texts]
        keys=[hashlib.sha256(t.encode('utf-8')).hexdigest() for t in prepared]
        with self._lock:
            self._load()
            import torch
            values={}
            missing=[];pending=set()
            for i,key in enumerate(keys):
                if key in self._cache:
                    values[key]=self._cache[key];self._cache.move_to_end(key)
                elif key not in pending:
                    missing.append(i);pending.add(key)
            for start in range(0,len(missing),self.batch_size):
                indices=missing[start:start+self.batch_size]
                inputs=self._tokenizer([prepared[i] for i in indices],padding=True,truncation=True,
                                       max_length=self.max_length,return_tensors='pt').to(self.device)
                with torch.inference_mode():
                    output=self._model(**inputs).last_hidden_state[:,-1,:].float()
                    vectors=torch.nn.functional.normalize(output,p=2,dim=1).cpu().numpy()
                if not np.isfinite(vectors).all():raise ModelError('nonfinite embedding')
                for i,vector in zip(indices,vectors):
                    values[keys[i]]=vector
                    if self.cache_entries:self._cache[keys[i]]=vector
                while len(self._cache)>self.cache_entries:self._cache.popitem(last=False)
            return np.stack([values[k] for k in keys])

    def encode_queries(self,texts):return self.encode(texts,query=True)
    def encode_documents(self,texts):return self.encode(texts,query=False)

    def clear_cache(self):
        with self._lock:self._cache.clear()

    def close(self):
        with self._lock:
            self._cache.clear();self._model=self._tokenizer=None


class Qwen3Reranker:
    def __init__(self,model_path,*,device='cpu',batch_size=16,max_length=512,
                 instruction=MEMORY_INSTRUCTION):
        self.path=Path(model_path).resolve()
        if not (self.path/'config.json').is_file():raise ValueError('local model directory required')
        if type(batch_size) is not int or batch_size<1:raise ValueError('positive batch size required')
        if type(max_length) is not int or not 128<=max_length<=32768:raise ValueError('invalid max_length')
        self.device,self.batch_size,self.max_length=device,batch_size,max_length
        self.instruction=instruction
        self._model=self._tokenizer=None
        self._lock=threading.RLock()
        self.pairs_scored=0

    def _load(self):
        if self._model is not None:return
        import torch
        from transformers import AutoModelForCausalLM,AutoTokenizer
        self._tokenizer=AutoTokenizer.from_pretrained(str(self.path),local_files_only=True,
                                                      trust_remote_code=False,padding_side='left')
        self._tokenizer.pad_token=self._tokenizer.eos_token
        dtype=torch.bfloat16 if self.device.startswith('cuda') else torch.float32
        self._model=AutoModelForCausalLM.from_pretrained(str(self.path),local_files_only=True,
            trust_remote_code=False,dtype=dtype,attn_implementation='sdpa').to(self.device).eval()
        self._yes=self._tokenizer.convert_tokens_to_ids('yes')
        self._no=self._tokenizer.convert_tokens_to_ids('no')
        self._prefix=self._tokenizer.encode(
            '<|im_start|>system\nDetermine whether the Document satisfies the Query and Instruct. '
            'Respond with only "yes" or "no".<|im_end|>\n<|im_start|>user\n',add_special_tokens=False)
        self._suffix=self._tokenizer.encode('<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n',add_special_tokens=False)

    def score(self, query, documents):
        if not isinstance(query,str):raise TypeError('query must be a string')
        documents=list(documents)
        if not documents:return []
        if any(not isinstance(d,str) for d in documents):raise TypeError('documents must be strings')
        with self._lock:
            self._load()
            import torch
            scores=[]
            for start in range(0,len(documents),self.batch_size):
                batch=documents[start:start+self.batch_size]
                header=self._tokenizer.encode(f'<Instruct>: {self.instruction}\n<Query>: {query}',
                    add_special_tokens=False,truncation=True,max_length=self.max_length//2)
                separator=self._tokenizer.encode('\n<Document>: ',add_special_tokens=False)
                available=self.max_length-len(self._prefix)-len(self._suffix)-len(header)-len(separator)
                ids=self._tokenizer(batch,add_special_tokens=False,padding=False,truncation=True,
                    max_length=available)['input_ids']
                ids=[header+separator+x for x in ids]
                inputs=self._tokenizer.pad({'input_ids':[self._prefix+x+self._suffix for x in ids]},
                                           padding=True,return_tensors='pt').to(self.device)
                with torch.inference_mode():
                    logits=self._model(**inputs,logits_to_keep=1,use_cache=False).logits[:,-1,:]
                    values=torch.softmax(logits[:,[self._no,self._yes]].float(),dim=-1)[:,1].cpu().tolist()
                if not all(math.isfinite(v) and 0<=v<=1 for v in values):raise ModelError('invalid reranker score')
                scores.extend(values);self.pairs_scored+=len(batch)
            return scores

    def rerank(self,query,candidates):
        candidates=list(candidates)
        scores=self.score(query,[x['text'] for x in candidates])
        rows=[{**x,'rerank_score':s,'relevance':s} for x,s in zip(candidates,scores)]
        rows.sort(key=lambda x:(-x['rerank_score'],str(x.get('memory_id',x.get('id','')))))
        return {'status':'ok','candidates':rows,'reranker_backend':'qwen3-local-trained'}

    def close(self):
        with self._lock:self._model=self._tokenizer=None
