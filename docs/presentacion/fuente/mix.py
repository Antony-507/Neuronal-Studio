# python mix.py -> out/mix.wav: voz + base musical sintetizada (Re mayor) + efectos, todo colocado desde film.json
import json,subprocess,numpy as np,soundfile as sf
F=json.load(open('film.json',encoding='utf-8')); sr=48000; N=int(F['total']*sr)+sr; rng=np.random.default_rng(11); t=np.arange(N)/sr
def good(n):  # tamaño cómodo para la FFT
    k=2**int(np.ceil(np.log2(n))); return min(v for v in (k,k*3//4,k*5//8) if v>=n)
def filt(x,f,k):  # Butterworth de orden 2 ida y vuelta (fase cero), por canales
    n=good(len(x)+sr); w=(np.fft.rfftfreq(n,1/sr)/f)**4; h=(1/(1+w) if k=='lowpass' else w/(1+w)); y=x if x.ndim==2 else x[:,None]
    y=np.stack([np.fft.irfft(np.fft.rfft(y[:,c],n)*h,n)[:len(x)] for c in range(y.shape[1])],1); return y if x.ndim==2 else y[:,0]
def fftconvolve(a,b): n=good(len(a)+len(b)); return np.fft.irfft(np.fft.rfft(a,n)*np.fft.rfft(b,n),n)
def put(b,x,at,g):
    i=int(at*sr); x=x[max(0,-i):]; i=max(0,i); n=min(len(x),N-i)
    if n>0: b[i:i+n]+=g*x[:n]
# voz: volumen igualado frase a frase, micro-fundido en los cortes
V=np.zeros((N,1),'f4')
for c in F['clips']:
    x,s=sf.read(f"{F['dir']}/{c['id']}.wav",always_2d=True)
    if s!=sr: m_=len(x)*sr//s; x=np.fft.irfft(np.fft.rfft(x,axis=0),m_,axis=0)*m_/len(x)   # la voz de referencia viene a 16 kHz
    a=max(0,int((c['a']-.03)*sr)); x=x[a:int((c['a']+c['d']+.12)*sr)].mean(1); f=int(.012*sr); x[:f]*=np.linspace(0,1,f); x[-f*3:]*=np.linspace(1,0,f*3)
    x=filt(x,75,'highpass'); r=np.sqrt(np.mean(x[np.abs(x)>.02]**2)); put(V,x[:,None]*(.12/r),c['t']-(c['a']*sr-a)/sr,1)
V=np.repeat(V,2,1)
# base: colchón de acordes largos + arpegio suave + subgrave
m=lambda n:440*2**((n-69)/12); CH=[[50,57,62,66,69],[47,54,62,66,71],[43,55,59,62,69],[45,57,61,64,71]]; L=8.0; M=np.zeros((N,2),'f4'); ir=rng.standard_normal((int(2.6*sr),2))*np.exp(-np.arange(int(2.6*sr))/sr*2.3)[:,None]; ir=filt(ir,3200,'lowpass'); ir/=np.sqrt((ir**2).sum(0))
n=int((L+3)*sr); tt=np.arange(n)/sr; env=np.clip(tt/2.6,0,1)**1.5*np.clip((L+3-tt)/3,0,1)**1.5; pads=[]; plk=lambda f:(np.sin(2*np.pi*f*tp)+.35*np.sin(4*np.pi*f*tp)*np.exp(-tp*5)+.12*np.sin(6*np.pi*f*tp)*np.exp(-tp*9))*np.exp(-tp*3.2)*np.clip(tp/.006,0,1)
tp=np.arange(int(1.6*sr))/sr
for ch in CH:
    p=np.zeros((n,2))
    for k,q in enumerate(ch):
        for d,pan in ((-.05,.25),(.045,.75)):
            f=m(q)*2**(d/12); w=sum(np.sin(2*np.pi*f*h*tt+rng.uniform(0,6.28))/h**1.9 for h in range(1,6))*(1+.12*np.sin(2*np.pi*(.09+.03*k)*tt+k)); p[:,0]+=w*(1-pan)*(1.2 if k==0 else .7); p[:,1]+=w*pan*(1.2 if k==0 else .7)
    pads.append(filt(p,1500,'lowpass')*env[:,None])
for i in range(int(F['total']/L)+1):
    B=np.zeros((int((L+6)*sr),2)); B[:n]+=pads[i%4]*.055; ch=CH[i%4]   # bloque de 8 s con su cola: reverb y filtro por bloque
    for j in range(16):
        if (i%8 in(0,1) and i<2) or rng.random()<.22: continue
        q=[ch[1],ch[2],ch[3],ch[4],ch[3]+12,ch[2]+12,ch[4],ch[3]][j%8]+12; pan=.5+.32*np.sin(j*1.7+i); x=plk(m(q))*(.8+.4*rng.random()); k=int((j*L/16+.01+rng.normal(0,.003))*sr); B[k:k+len(x)]+=.05*np.stack([x*(1-pan),x*pan],1)
    B=filt(B+.275*np.stack([fftconvolve(B[:,k],ir[:,k])[:len(B)] for k in(0,1)],1),38,'highpass'); B[-sr:]*=np.linspace(1,0,sr)[:,None]; put(M,B,i*L-(0 if i else 1),1)
M*=np.clip(t/1.5,0,1)[:,None]*np.clip((F['total']-t)/3,0,1)[:,None]
# efectos: el pico de cada uno cae en su instante
G=dict(logo=(-15,.298),chapter=(-15,.749),whoosh=(-20,.265),tick=(-19,.004),swell=(-22,.733),result=(-22,.018)); S=np.zeros((N,2),'f4')
for c in F['cues']:
    x,s=sf.read(f"sfx/{c['k']}.wav",always_2d=True); assert s==sr; x=np.repeat(x,2,1) if x.shape[1]==1 else x; g,pk=G[c['k']]; put(S,x,c['t']-pk,10**((g+rng.uniform(-1,1)*(c['k']=='tick'))/20))
# la música baja cuando hay voz
pt=[]
for c in F['clips']:
    a,b=c['t']-.4,c['t']+c['d']+.1
    if pt and a<pt[-1][0]: pt.pop(); pt[-1]=(max(pt[-1][0],b),1); pt.append((pt[-1][0]+.5,0)); continue
    pt+=[(a,0),(a+.35,1),(b,1),(b+.5,0)]
e=np.interp(t,*zip(*pt))
M*=10**((-3-7.5*e)/20)[:,None].astype('f4'); rm=lambda x:20*np.log10(np.sqrt(np.mean(x**2))+1e-9); X=(V+M*1.0+S)[:int(F['total']*sr)]
print('voz %.1f  música %.1f  efectos %.1f dB rms'%(rm(V),rm(M),rm(S)),'NaN' if np.isnan(X).any() else ''); sf.write('out/raw.wav',X/max(1,np.abs(X).max()),sr,'PCM_24')
import re
def lufs(p): e=subprocess.run(['ffmpeg','-hide_banner','-nostats','-i',p,'-af','ebur128=peak=true:framelog=quiet','-f','null','-'],capture_output=True,text=True,encoding='utf-8',errors='replace').stderr; return [float(re.search(k+r':\s+(-?[\d.]+)',e).group(1)) for k in('I','LRA','Peak')]
i=lufs('out/raw.wav'); subprocess.run(['ffmpeg','-v','error','-y','-i','out/raw.wav','-af',f"volume={-15-i[0]:.2f}dB,alimiter=limit=0.79:attack=4:release=80:level=disabled",'-ar','48000','-c:a','pcm_s24le','out/mix.wav'],check=True); print('antes',i,'después',lufs('out/mix.wav'),'(LUFS, LRA, dBTP)')
