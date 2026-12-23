import os,sys,json,subprocess,urllib.request,urllib.error,hashlib,soundfile as sf
from guion import clips
C=clips(); API='https://api.elevenlabs.io'
def key():
    if os.environ.get('ELEVENLABS_API_KEY'): return os.environ['ELEVENLABS_API_KEY']
    import winreg
    try: return winreg.QueryValueEx(winreg.OpenKey(winreg.HKEY_CURRENT_USER,'Environment'),'ELEVENLABS_API_KEY')[0]
    except OSError: return None
def call(path,body=None):
    r=urllib.request.Request(API+path,data=json.dumps(body).encode() if body else None,headers={'xi-api-key':key(),'Content-Type':'application/json'})
    try: return urllib.request.urlopen(r,timeout=120).read()
    except urllib.error.HTTPError as e: sys.exit(f'ElevenLabs {e.code}: '+e.read().decode()[:400])
def eleven(voice,model):
    os.makedirs('voz-eleven',exist_ok=True)
    for i,(id,t) in enumerate(C):
        out=f'voz-eleven/{id}.wav'; tag=hashlib.sha1((voice+model+t).encode()).hexdigest(); mark=out+'.txt'
        if os.path.exists(out) and os.path.exists(mark) and open(mark).read()==tag: continue   # no gastar créditos dos veces
        b={'text':t,'model_id':model,'seed':7,'previous_text':C[i-1][1] if i else None,'next_text':C[i+1][1] if i+1<len(C) else None}
        mp3=call(f'/v1/text-to-speech/{voice}?output_format=mp3_44100_128',{k:v for k,v in b.items() if v is not None})
        subprocess.run(['ffmpeg','-v','error','-y','-i','-','-ar','48000','-ac','1',out],input=mp3,check=True); open(mark,'w').write(tag); print(id,flush=True)
def local():
    os.makedirs('voz-ref',exist_ok=True); json.dump([[i,t] for i,t in C],open('clips.json','w',encoding='utf-8'),ensure_ascii=False)
    subprocess.run(['powershell.exe','-NoProfile','-ExecutionPolicy','Bypass','-File','voz.ps1'],check=True)
def durs(d):
    import numpy as np; r={}
    for id,_ in C:
        x,sr=sf.read(f'{d}/{id}.wav'); x=x if x.ndim==1 else x.mean(1); on=np.flatnonzero(np.abs(x)>.008); r[id]=[round(on[0]/sr,3),round((on[-1]+1)/sr,3)]
    json.dump(dict(dir=d,clips=r),open('durs.json','w')); print(d,'habla total',round(sum(b-a for a,b in r.values()),1),'s')
if __name__=='__main__':
    m=sys.argv[1]
    if m=='estado': print('clave:',bool(key()))
    elif m=='voces':
        for v in json.loads(call('/v2/voices?language=es&page_size=40'))['voices']: print(v['voice_id'],v['name'],v.get('labels'))
    elif m=='modelos':
        for v in json.loads(call('/v1/models')): print(v['model_id'],v.get('can_do_text_to_speech'),v.get('model_rates'),any(l['language_id'].startswith('es') for l in v.get('languages') or []))
    elif m=='eleven': eleven(sys.argv[2],sys.argv[3]); durs('voz-eleven')
    else: local(); durs('voz-ref')
