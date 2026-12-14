from support import *
from shared_eval import local_models
from moyuan_evidence_memory import prepare,score_ids,scored_views
import torch
import numpy as np
def validate(model):
    q='上次书店活动后我把地图放在哪里了？'
    texts=['我周五把地图放回书店的蓝色文件夹里。','天气晴朗，周末大家约好吃饭。','说话人甲：地图放哪？\n说话人乙：蓝色文件夹。'*6,
           '编辑：请先看通知。\n同学：我借走了地图。\n老师：记得还给书店。'*8]
    native=model.score(q,texts)
    with model._lock,torch.inference_mode():
        head,tokens,*_=prepare(model,q,texts)
        cap=model.max_length-len(head)-len(model._suffix)
        vals,cost,cache=score_ids(model,head,[t[:cap] for t in tokens])
    max_error=max(abs(a-b) for a,b in zip(vals,native));assert cache and max_error<=.035,(native,vals)
    policy={'record_tokens':2752,'dialogue_tokens':3520,'max_width':320,'share':.30,'weight':.85}
    out,tr=scored_views(model,q,texts,.6,policy)
    assert tr['padded_tokens']<=tr['budget'] and len(out)==len(texts)
    return {'max_probability_error':max_error,'native':native,'cached':vals,'shared':cache,'forward_tokens':cost}
if __name__=='__main__':
    models=local_models();v=validate(models[1]);save(LOG/'model-check.json',v);print(v,flush=True)
