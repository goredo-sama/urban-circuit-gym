import numpy as np, sys
from scipy.signal import fftconvolve, butter, sosfilt
SR=44100
N=lambda n: 440*2**((n-69)/12)
NOTE={'C':0,'D':2,'E':4,'F':5,'G':7,'A':9,'B':11}
def m(s): # 'C#5'
    b=NOTE[s[0]]; i=1
    if s[1]=='#': b+=1;i=2
    if s[1]=='b': b-=1;i=2
    return 12*(int(s[i:])+1)+b
def env(n,a,d):
    t=np.arange(n)/SR; e=np.exp(-t/d); k=int(a*SR); 
    if k>0: e[:k]*=np.linspace(0,1,k)
    return e
def bell(f,dur):
    n=int((dur+2.5)*SR); t=np.arange(n)/SR; y=np.zeros(n)
    for r,a,d in [(1,1,1.2),(2,.45,.6),(3,.18,.35),(4.2,.12,.2),(5.4,.08,.12)]:
        y+=a*np.sin(2*np.pi*f*r*t)*env(n,.002,d)
    return y
def glock(f,dur):
    n=int((dur+1.5)*SR); t=np.arange(n)/SR
    return (np.sin(2*np.pi*f*t)+.3*np.sin(2*np.pi*f*2.76*t)*env(n,0,.15))*env(n,.001,.7)
def bass(f,dur):
    n=int((dur+.3)*SR); t=np.arange(n)/SR
    y=np.sin(2*np.pi*f*t)+.35*np.sin(2*np.pi*2*f*t)+.15*np.sin(2*np.pi*3*f*t)
    return y*env(n,.005,.5)*np.clip((dur+.25-t)/.25,0,1)
def pad(fs,dur):
    n=int((dur+.6)*SR); t=np.arange(n)/SR; y=np.zeros(n)
    for f in fs:
        for dt in (-.004,.004): y+=np.sin(2*np.pi*f*(1+dt)*t)+.3*np.sin(2*np.pi*2*f*(1+dt)*t)
    a=np.clip(t/.25,0,1)*np.clip((dur+.5-t)/.5,0,1); return y*a/len(fs)
rng=np.random.default_rng(7)
def sleigh(n_s=.18):
    n=int(n_s*SR); x=rng.standard_normal(n)
    sos=butter(4,[6000,12000],'bandpass',fs=SR,output='sos'); x=sosfilt(sos,x)
    # many tiny jingles
    am=np.zeros(n)
    for k in range(10): s=rng.integers(0,n//2); am[s:]+=np.exp(-np.arange(n-s)/SR/.03)
    return x*am*env(n,.002,.08)
CH={'C':['C3','E3','G3'],'F':['F3','A3','C4'],'G':['G2','B2','D3','F3'],'D7':['D3','F#3','A3','C4'],'Am':['A2','C3','E3'],'E7':['E3','G#3','B3','D4'],'Dm':['D3','F3','A3']}
ROOT={'C':'C2','F':'F2','G':'G2','D7':'D2','Am':'A2','E7':'E2','Dm':'D2'}
def render(mel,chords,bpm,beats_bar,intro_bars,out,tail=2.5,lead=bell,oct=0):
    b=60/bpm; total=(intro_bars*beats_bar+sum(d for _,d in mel))*b+tail
    L=int(total*SR)+SR*3; Ml=np.zeros(L);Bs=np.zeros(L);Pd=np.zeros(L);Sl=np.zeros(L)
    def add(buf,x,t):
        i=int(t*SR); x=x[:L-i]; buf[i:i+len(x)]+=x
    t0=intro_bars*beats_bar*b
    t=t0
    for n,d in mel:
        if n!='r': add(Ml,lead(N(m(n)+12*oct),d*b),t)
        t+=d*b
    mel_end=t
    # chords per bar starting at t0 (+pickup offset handled by chords list of (chord,beats))
    t=t0
    for c,d in chords:
        add(Pd,pad([N(m(x)) for x in CH[c]],d*b),t)
        for k in range(int(d)):
            if k%(2 if beats_bar==4 else 3)==0 or beats_bar==3: add(Bs,bass(N(m(ROOT[c])+ (7 if (beats_bar==4 and k%4==2) else 0)),b*.9),t+k*b)
        t+=d*b
    # sleigh bells on 8ths across intro+song
    k=0; tt=0
    while tt<mel_end:
        acc=1 if (k%2==0) else .55
        add(Sl,sleigh()*acc,tt); tt+=b/2; k+=1
    mix=.55*Ml+.32*Bs+.10*Pd+.20*Sl
    ir_n=int(2.2*SR); ir=rng.standard_normal(ir_n)*np.exp(-np.arange(ir_n)/SR/.55); ir[0]=0
    sos=butter(2,5000,'low',fs=SR,output='sos'); ir=sosfilt(sos,ir); ir/=np.sqrt((ir**2).sum())
    wet=fftconvolve(mix,ir)[:L]
    y=mix+.28*wet
    y=y[:int(total*SR)]
    fo=int(1.5*SR); y[-fo:]*=np.linspace(1,0,fo)**1.5
    y=np.tanh(1.2*y/np.abs(y).max())/np.tanh(1.2)*0.89
    st=np.stack([y,np.concatenate([np.zeros(220),y[:-220]])],1)
    import wave
    w=wave.open(out,'wb'); w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR); w.writeframes((st*32767).astype('<i2').tobytes()); w.close()
    print(out,round(total,2))
# Jingle Bells (J. Pierpont, 1857 - dominio público): frases 1 y 4 del coro
JB=[('E5',1),('E5',1),('E5',2),('E5',1),('E5',1),('E5',2),('E5',1),('G5',1),('C5',1.5),('D5',.5),('E5',4),
    ('F5',1),('F5',1),('F5',1),('F5',1),('F5',1),('E5',1),('E5',1),('E5',.5),('E5',.5),('G5',1),('G5',1),('F5',1),('D5',1),('C5',4)]
JBc=[('C',4),('C',4),('C',4),('C',4),('F',4),('C',4),('G',4),('C',4)]
render(JB,JBc,150,4,2,'/home/claude/musica/navidad-jingle.wav')
# We Wish You a Merry Christmas (tradicional inglés - dominio público)
WW=[('G4',1),('C5',1),('C5',.5),('D5',.5),('C5',.5),('B4',.5),('A4',1),('A4',1),('A4',1),('D5',1),('D5',.5),('E5',.5),('D5',.5),('C5',.5),('B4',1),('G4',1),('G4',1),
    ('E5',1),('E5',.5),('F5',.5),('E5',.5),('D5',.5),('C5',1),('A4',1),('G4',.5),('G4',.5),('A4',1),('D5',1),('B4',1),('C5',3)]
WWc=[('C',1),('C',3),('F',3),('D7',3),('G',3),('E7',3),('Am',3),('F',1.5),('G',1.5),('C',3)]
render(WW,WWc,150,3,2,'/home/claude/musica/anonuevo-wewish.wav',lead=glock)
