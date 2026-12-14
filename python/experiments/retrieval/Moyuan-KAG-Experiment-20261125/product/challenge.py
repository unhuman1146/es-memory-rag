"""Synthetic transfer/abstention set. Both languages share persona splits and conditions."""
import hashlib
import random

PROJECTS = [('青禾','Cedar'),('远星','Orion'),('云舟','Maple'),('星桥','Aster'),('春山','Willow'),('海月','Coral'),('蓝帆','Linden'),('松影','Iris')]
PEOPLE = [('林岚','Alice'),('周枫','Robin'),('许越','Quinn'),('唐雨','Morgan'),('沈予','Riley'),('叶舟','Casey'),('文熙','Blair'),('程晓','Sam')]
CITIES = [('杭州','York'),('苏州','Bath'),('广州','Leeds'),('宁波','Perth'),('厦门','Oslo'),('上海','Rome'),('南京','Bern'),('北京','Lyon')]
KINDS = ('complete','paraphrase','missing','conflict','denial','future','foreign')
def generate():
    groups,items,gold={},{},{}
    for lang_index,lang in enumerate(('zh','en')):
        for i in range(8):
            group=f'challenge-{lang}-{i}'
            docs,qs=[],[]
            for k,kind in enumerate(KINDS):
                j=(k+i)%8
                p=PROJECTS[j][lang_index]
                person=PEOPLE[j][lang_index]
                city=CITIES[j][lang_index]
                alt=CITIES[(j+1)%8][lang_index]
                qid=f'{group}-q{k}'
                prefix=hashlib.sha256(qid.encode()).hexdigest()[:12]
                def record(tag,zh,en,stamp=1,owner=group):
                    did=f'{group}|{prefix}-{tag}'
                    docs.append({'id':did,'text':(zh,en)[lang_index], 'metadata':{'source_ids':[did],'turn':stamp,'owner':owner,'chronological':True,'speaker':'self'}})
                    return did
                a=record('a',f'{p}项目的负责人是{person}',f'The lead of Project {p} is {person}.')
                b=None
                if kind!='missing':
                    b=record('b',f'{person}在{city}工作',f'{person} works in {city}.',stamp=3 if kind=='future' else 1,owner='foreign' if kind=='foreign' else group)
                if kind=='conflict':record('c',f'{person}在{alt}工作',f'{person} works in {alt}.')
                if kind=='denial':record('d',f'{person}不在{city}工作',f'{person} does not work in {city}.')
                record('d1',f'{p}项目的负责人工作安排周五更新',f'The lead of Project {p} has a work scheduling meeting on Friday.')
                record('d2',f'{p}项目的负责人在哪里工作尚待核对',f'The work location of the lead of Project {p} needs review.')
                q=(f'{p}项目的负责人在哪座城市工作？',f'Where does the lead of Project {p} work?')[lang_index]
                if kind=='paraphrase':
                    q=(f'负责{p}项目的那个人平时在哪儿上班？',f'Which city is home to the person in charge of Project {p} for work?')[lang_index]
                qs.append({'id':qid,'cluster':str(i),'group':group,'language':lang,'cutoff':2,'query':q,'pair_id':f'challenge-{i}-{k}'})
                gold[qid]={'kind':kind,'evidence':[a,b] if kind in ('complete','paraphrase') else []}
            random.Random(441+i).shuffle(docs)
            groups[group]=docs
            items[group]=qs
    return groups,items,gold

