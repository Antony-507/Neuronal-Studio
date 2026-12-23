import json; from guion import *
R=json.load(open('rects.json')); D=json.load(open('data.json',encoding='utf-8')); V=json.load(open('durs.json')); C=V['clips']
R['paleta']['caja']=[450,406,540,88]; R['publicar']['lista']=[780,112,612,34]
g=R['olvido']['gate']; R['olvido']['gate']=[g[0],g[1],551,g[3]]
hd=R['disenar']['heads']; R['disenar']['heads']=[R['disenar']['dim'][0]-572 if False else 222,hd[1],572,hd[3]]
R['olvido2']['limpieza']=[1288,103,84,24]
R['ajustes']['rutas']=[226,186,1148,182]
clips=[];cues=[];sc=[]
def say(id,t): a,b=C[id]; clips.append(dict(id=id,t=round(t,3),a=a,d=round(b-a,3))); return t+b-a
cue=lambda t,k:cues.append(dict(t=round(t,3),k=k))
t=0.0; cue(.15,'logo'); v=[]; e=1.5
for i,_ in enumerate(INTRO): s=e+(.35 if i else 0); e=say(f'intro-{i}',s); v.append([s,e])
sc.append(dict(type='intro',t0=0,v=v)); t=e+.6; sc[-1]['t1']=t
def steps(lines,pid,t,out):
    for i,l in enumerate(lines):
        s0=t; ve=say(f'{pid}-{i}',s0+.5); t=ve+.3; ks=l['key'].split('+'); n=len(ks); a=[round(s0+.95+k*max(.55,(t-s0-1.6)/n),3) for k in range(n)]
        for x in a: cue(x,'tick')
        out.append(dict(s0=s0,s1=t,opt=l['opt'],desc=l['desc'],shot=l['shot'],rects=[R[l['shot']][k] for k in ks],at=a))
    return t
ch=None
for n,s in enumerate(S):
    if s['ch']!=ch:
        ch=s['ch']; cue(t-.1,'chapter'); ve=say('ch-'+ch,t+.6); e=max(t+2.7,ve+.55); sc.append(dict(type='chapter',t0=t,t1=e,name=ch,num=[*CH].index(ch)+1,items=[[x['title'],x['icon']] for x in S if x['ch']==ch])); t=e
    cue(t-.05,'whoosh'); o=dict(type='section',id=s['id'],n=n,t0=t,ch=ch,title=s['title'],icon=s['icon'],purpose=s['purpose'],rtext=s['rtext'],steps=[])
    t=max(t+3.0,say(s['id']+'-open',t+.65)+.5); o['o1']=t; t=steps(s['lines'],s['id'],t,o['steps'])
    o['r0']=t; cue(t+.05,'swell'); cue(t+.75,'result'); t=max(t+6.2,say(s['id']+'-res',t+.55)+1.3); o['t1']=t; sc.append(o)
cue(t-.05,'whoosh'); o=dict(type='section',id='paleta',n=14,t0=t,title='Paleta',icon='terminal',steps=[],o1=t,mini=True); t=steps(OUTRO[:1],'outro',t,o['steps']); o['r0']=o['t1']=t; sc.append(o)
cue(t-.1,'chapter'); a=t+.5; b=say('outro-1',a); c=b+.7; cue(c-.35,'logo'); e=say('outro-2',c); sc.append(dict(type='outro',t0=t,v=[[a,b],[c,e]],t1=e+3.2)); t=e+3.2
json.dump(dict(total=round(t,3),scenes=sc,clips=clips,cues=cues,dir=V['dir'],data=D,secs=[[s['title'],s['icon'],s['ch']] for s in S],icons=json.load(open('icons.json'))),open('film.json','w',encoding='utf-8'),ensure_ascii=False)
print('total',round(t/60,2),'min',len(cues),'efectos')
