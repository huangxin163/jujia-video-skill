#!/usr/bin/env python3
"""国风轻快型 BGM 原创合成脚本（无采样、无外部素材，生成音乐无版权问题，可商用）。

风格：112 BPM，D 宫调五声音阶，古筝拨弦（Karplus-Strong 合成）+ 笛子旋律
+ 轻鼓/木鱼/沙锤，中国风但不庄重。时长 75 秒，立体声 44.1kHz。
依赖：numpy、scipy。运行：python3 make_bgm.py
输出：/tmp/spice-bgm/bgm.wav（混音时压低在人声之下，约 -18~-22 LUFS 相对人声）
"""
import numpy as np
from scipy.signal import lfilter, butter, sosfilt, fftconvolve
import wave, struct, os

SR=44100; BPM=112; BEAT=60/BPM; BARS=35; DUR=BARS*4*BEAT  # exactly 75.0s
N=int(round(DUR*SR))
rng=np.random.default_rng(20261219)
mix=np.zeros((N,2))

def add(sig, start_s, pan=0.0, gain=1.0):
    i=int(round(start_s*SR)); 
    if i>=N: return
    sig=sig*gain
    end=min(N,i+len(sig)); sig=sig[:end-i]
    l=np.sqrt((1-pan)/2)*np.sqrt(2); r=np.sqrt((1+pan)/2)*np.sqrt(2)
    # equal-power-ish, center =1
    mix[i:end,0]+=sig*l/ np.sqrt(2)*1.41421356/1.41421356
    mix[i:end,1]+=sig*r/ np.sqrt(2)*1.41421356/1.41421356

def midi_f(m): return 440*2**((m-69)/12)

# Karplus-Strong plucked string (guzheng-like)
def pluck(midi, dur=1.6, bright=0.5, decay=0.996):
    f=midi_f(midi); n=int(dur*SR); period=max(2,int(round(SR/f)))
    exc=rng.standard_normal(period)
    # lowpass excitation for mellower tone: simple smoothing passes by brightness
    passes=int(round((1-bright)*4))
    for _ in range(passes):
        exc=np.convolve(np.r_[exc,exc[:1]],[0.5,0.5],'valid')
    x=np.zeros(n); x[:period]=exc
    a=np.zeros(period+2); a[0]=1; a[period]=-0.5*decay; a[period+1]=-0.5*decay
    y=lfilter([1.0],a,x)
    # gentle body resonance + attack click
    t=np.arange(n)/SR
    y=y*np.exp(-t*0.35)
    y+=0.06*np.sin(2*np.pi*f*t)*np.exp(-t*18)  # pick transient body
    peak=np.max(np.abs(y))+1e-9
    return y/peak

pluck_cache={}
def get_pluck(midi,bright=0.55,decay=0.9965):
    key=(midi,bright,decay)
    if key not in pluck_cache: pluck_cache[key]=pluck(midi,1.8,bright,decay)
    return pluck_cache[key]

# D gong pentatonic scale, index 0 = D4 (62)
OFF=[0,2,4,7,9]
def scale_midi(idx, base=62):
    return base+12*(idx//5)+OFF[idx%5]

# chord roots (scale idx) for 8-bar phrase: D A Bm A D D A D
ROOTS=[0,3,-1,3,0,0,3,0]
PAT=[0,2,4,5,4,2,4,2]  # eighth-note arpeggio in scale steps

def guzheng_bar(bar, root_idx, energy=1.0, gliss=False):
    t0=bar*4*BEAT
    if gliss:
        for k in range(10):
            idx=root_idx+k
            add(get_pluck(scale_midi(idx),0.7,0.995), t0+k*0.045, pan=-0.3+0.06*k, gain=0.16*energy)
    for e in range(8):
        idx=root_idx+PAT[e]
        vel=[0.34,0.20,0.26,0.20,0.30,0.20,0.26,0.22][e]*energy
        pan=-0.25+0.07*e
        add(get_pluck(scale_midi(idx)), t0+e*BEAT/2, pan=pan, gain=vel)
        if e in (0,4):  # octave shimmer on beats 1,3
            add(get_pluck(scale_midi(idx+5),0.65,0.995), t0+e*BEAT/2, pan=-pan, gain=vel*0.35)
    # bass plucks beats 1 and 3
    add(get_pluck(scale_midi(root_idx,50),0.35,0.9975), t0, pan=0, gain=0.42*energy)
    add(get_pluck(scale_midi(root_idx+4,50),0.35,0.9975), t0+2*BEAT, pan=0, gain=0.30*energy)

def woodblock(t,gain=0.10,f=820):
    n=int(0.09*SR); tt=np.arange(n)/SR
    sig=np.sin(2*np.pi*f*tt)*np.exp(-tt*70)+0.4*rng.standard_normal(n)*np.exp(-tt*220)
    add(sig,t,pan=0.15,gain=gain)
def shaker(t,gain=0.035):
    n=int(0.05*SR); tt=np.arange(n)/SR
    noise=rng.standard_normal(n)
    sos=butter(2,6000,btype='high',fs=SR,output='sos')
    sig=sosfilt(sos,noise)*np.exp(-tt*90)
    add(sig,t,pan=-0.2,gain=gain)
def drum(t,gain=0.16):
    n=int(0.22*SR); tt=np.arange(n)/SR
    f=95-35*tt/0.22
    sig=np.sin(2*np.pi*np.cumsum(f)/SR)*np.exp(-tt*16)
    add(sig,t,pan=0,gain=gain)

# Flute (dizi-like): harmonic tone, delayed vibrato, breath noise
def flute_note(midi,dur,gain=0.30):
    n=int(dur*SR); t=np.arange(n)/SR; f=midi_f(midi)
    vib_depth=0.006*np.clip((t-0.18)/0.25,0,1)
    inst_f=f*(1+vib_depth*np.sin(2*np.pi*5.2*t))
    phase=2*np.pi*np.cumsum(inst_f)/SR
    sig=(np.sin(phase)+0.32*np.sin(2*phase+0.3)+0.10*np.sin(3*phase)+0.035*np.sin(4*phase))
    # breath noise bandpassed around 2-4k
    noise=rng.standard_normal(n)
    sos=butter(2,[1800,4500],btype='band',fs=SR,output='sos')
    sig=sig+0.05*sosfilt(sos,noise)
    atk=min(0.07,dur*0.25); rel=min(0.12,dur*0.35)
    env=np.ones(n)
    na=int(atk*SR); nr=int(rel*SR)
    env[:na]=0.5-0.5*np.cos(np.pi*np.arange(na)/na)
    env[-nr:]*=0.5+0.5*np.cos(np.pi*np.arange(nr)/nr)
    # slight swell
    env*=0.9+0.1*np.sin(np.pi*np.clip(t/dur,0,1))
    return sig*env*gain

# melody: (midi, beats) per bar, D5=74 E5=76 F#5=78 A5=81 B5=83 D6=86
PHRASE=[
 [(78,1),(81,1),(83,1),(81,1)],
 [(78,1.5),(76,0.5),(74,2)],
 [(74,1),(78,1),(81,1),(83,1)],
 [(81,1.5),(78,0.5),(76,2)],
 [(78,1),(81,1),(86,1),(83,1)],
 [(81,1),(83,1),(81,1),(78,1)],
 [(76,1),(78,1),(81,1),(78,1)],
 [(76,1.5),(74,2.5)],
]
PHRASE2=[
 [(81,1),(83,1),(86,1),(83,1)],
 [(81,1.5),(78,0.5),(76,2)],
 [(78,1),(81,1),(83,1),(81,1)],
 [(78,1.5),(76,0.5),(74,2)],
 [(76,1),(78,1),(81,1),(83,1)],
 [(86,1.5),(83,0.5),(81,2)],
 [(83,1),(81,1),(78,1),(76,1)],
 [(78,1.5),(74,2.5)],
]

# intro 2 bars guzheng only
for bar in range(2):
    guzheng_bar(bar, ROOTS[bar], energy=0.85, gliss=(bar==0))
# 4 melody cycles = 32 bars (bars 2..33)
for cyc in range(4):
    phrase=PHRASE if cyc%2==0 else PHRASE2
    for b in range(8):
        bar=2+cyc*8+b
        energy=0.95 if cyc<3 else 0.88
        guzheng_bar(bar, ROOTS[b], energy=energy, gliss=(b==0))
        t=bar*4*BEAT
        for midi,beats in phrase[b]:
            dur=beats*BEAT
            # tiny grace note before long notes in later cycles
            if cyc>=2 and beats>=1.5:
                add(flute_note(midi+2,0.09,0.16), t-0.07, pan=0)
            add(flute_note(midi,dur*0.98,0.30), t, pan=0)
            t+=dur
# outro bar 34: gliss + final low D + flute D held softly
bar=34; t0=bar*4*BEAT
for k in range(12):
    add(get_pluck(scale_midi(k),0.7,0.9955), t0+k*0.05, pan=-0.35+0.06*k, gain=0.17)
add(get_pluck(scale_midi(0,50),0.35,0.998), t0, pan=0, gain=0.45)
add(get_pluck(scale_midi(5),0.55,0.997), t0+0.6, pan=0.1, gain=0.25)
add(flute_note(74,3.6*BEAT,0.22), t0, pan=0)

# percussion throughout (skip outro)
for bar in range(34):
    t0=bar*4*BEAT
    drum(t0,0.13)
    woodblock(t0+1*BEAT,0.07); woodblock(t0+3*BEAT,0.07)
    for e in range(8):
        shaker(t0+e*BEAT/2, 0.028 if e%2 else 0.018)

# stereo reverb: decaying noise IR
ir_len=int(1.6*SR); tt=np.arange(ir_len)/SR
ir=np.stack([rng.standard_normal(ir_len)*np.exp(-tt*3.2),
             rng.standard_normal(ir_len)*np.exp(-tt*3.2)],axis=1)
sos=butter(2,4500,btype='low',fs=SR,output='sos')
ir=sosfilt(sos,ir,axis=0); ir/=np.max(np.abs(ir))
wet=np.stack([fftconvolve(mix[:,0],ir[:,0])[:N],
              fftconvolve(mix[:,1],ir[:,1])[:N]],axis=1)
wet/= (np.max(np.abs(wet))+1e-9)
out=mix+0.16*wet*np.max(np.abs(mix))

# fades
fi=int(0.25*SR); out[:fi]*=np.linspace(0,1,fi)[:,None]
fo=int(2.2*SR); out[-fo:]*=(0.5+0.5*np.cos(np.pi*np.arange(fo)/fo))[:,None]
peak=np.max(np.abs(out)); out=out/peak*0.82
print("duration",N/SR,"peak_before_norm",peak,"rms",float(np.sqrt(np.mean(out**2))))
os.makedirs("/tmp/spice-bgm",exist_ok=True)
with wave.open("/tmp/spice-bgm/bgm.wav","wb") as w:
    w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR)
    w.writeframes((np.clip(out,-1,1)*32767).astype(np.int16).tobytes())
print("wav written")
