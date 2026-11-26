"""Score + foley for the build-sequence film, driven by events.json (exported from the page).

96 bpm, 4/4, bar = 2.5 s. Palette (3D Map Explainer): low plucked pulse, harp / music-box chimes for each thing that
lights up, frame drum on downbeats, a horn-like swell under the buildings, a low sine pedal with 2nd/3rd harmonics.
Everything is synthesised or physically modelled: no sample downloads.
writes out/mix.wav (48 kHz, stereo, float32)
"""
import json, os, sys

import numpy as np
import soundfile as sf

LIB = os.environ.get('LIB', '/home/user/lemomo-ai/lemo-opuscar')
sys.path.insert(0, os.path.join(LIB, 'core', 'audio'))
from sfx import SR, t_, env_exp, bp, lp, hp, noise, norm, brown, click, whoosh, thump, ding, compress, limit, add  # noqa: E402
from pluck import pluck  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ev = json.load(open(os.path.join(HERE, 'events.json')))
DUR = float(ev['dur']); EV = ev['ev']
N = int((DUR + 1.0) * SR)
music = np.zeros((N, 2), np.float32)
fx = np.zeros((N, 2), np.float32)
BEAT = 60 / 96; BAR = 4 * BEAT
rng = np.random.default_rng(7)


def hz(m): return 440.0 * 2 ** ((m - 69) / 12)


def tone(m, d, harm=(1, .35, .15), att=.05, rel=.4):
    t = t_(d); y = sum(a * np.sin(2 * np.pi * hz(m) * (k + 1) * t) for k, a in enumerate(harm))
    e = np.minimum(1, t / att) * np.minimum(1, (d - t) / rel)
    return (y * np.clip(e, 0, 1)).astype(np.float32)


def swell(ms, d, cutoff=(300, 1800)):
    """horn-like: band-limited saw stack with a rising low-pass"""
    t = t_(d); y = np.zeros_like(t)
    for m in ms:
        f = hz(m)
        for k in range(1, 12):
            y += np.sin(2 * np.pi * f * k * t + k) / k
    seg_n = 8; out = np.zeros_like(y); L = len(y) // seg_n
    for i in range(seg_n):  # piecewise filter sweep
        a, b = i * L, (i + 1) * L if i < seg_n - 1 else len(y)
        fc = cutoff[0] + (cutoff[1] - cutoff[0]) * (i / (seg_n - 1))
        out[a:b] = lp(y, fc, 2)[a:b]
    e = np.sin(np.pi * np.clip(t / d, 0, 1)) ** 1.5
    return (out * e).astype(np.float32)


# chords per bar (MIDI roots for the pulse), D minor -> D major at the end
D2, F2, G2, A1, Bb1, C2, A2 = 38, 41, 43, 33, 34, 36, 45
ROOTS = {2: D2, 3: D2, 4: Bb1 + 12 - 12, 5: G2 - 12, 6: D2, 7: Bb1, 8: F2 - 12, 9: C2, 10: Bb1, 11: C2, 12: D2, 13: D2}

# ---- pedal (whole film) ----
ped = tone(D2, DUR, harm=(1, .45, .22), att=1.5, rel=2.5) * .55
add(music, lp(ped, 400), 0.0, .14)
add(music, lp(tone(A2, DUR - 6, harm=(1, .3, .12), att=2.5, rel=3), 500), 5.0, .14, .2)
add(music, lp(tone(D2 + 4 + 12, 5, harm=(1, .3), att=1.2, rel=2.5), 600), 30.0, .18, -.2)   # F#3: D major at the end

# ---- plucked pulse (bars 3..12) ----
for bar in range(2, 12):
    t0 = bar * BAR; root = ROOTS.get(bar, D2)
    dense = 2 if 5 <= bar <= 6 else 1                        # doubles under the grading
    steps = 8 * dense
    for k in range(steps):
        tt = t0 + k * BAR / steps
        if 12.2 <= tt < 12.5 or 24.4 <= tt < 25.0:         # the two silences
            continue
        p = root + (7 if k % 4 == 2 else 0) + (12 if k % 8 == 6 else 0)
        v = .55 + .25 * (k % 4 == 0)
        add(music, pluck('upright_bass_pizz', p + 12, vel=v), tt, .5, -.15)

# ---- spiccato run with the roads (21.25..24.4) ----
arp = [62, 65, 69, 74, 72, 69, 65, 69]
for k in range(int((24.4 - 21.25) / (BEAT / 4))):
    tt = 21.25 + k * BEAT / 4
    add(music, pluck('nylon_guitar', arp[k % 8] + (12 if k >= 16 else 0), dur=.12, vel=.55, damp=.7), tt, .35, .25)

# ---- horn swell under the buildings ----
add(music, swell([50, 57, 62], 5.2), 25.0, .05, 0)

# ---- chimes: phase labels, line closing, water, end ----
CH = {1: 81, 2: 79, 3: 77, 4: 81, 5: 84, 6: 86, 7: 86}
for e in EV:
    if e['type'] == 'phase':
        add(music, pluck('music_box', CH.get(e.get('n', 1), 81), vel=.5), e['t'], .5, .3)
    if e['type'] == 'chime':
        add(music, pluck('harp', 74, vel=.6), e['t'], .5, -.2); add(music, pluck('harp', 81, vel=.5), e['t'] + .08, .4, .2)
    if e['type'] == 'water':
        add(music, pluck('harp', [69, 72, 74, 76, 79, 81, 84][e.get('n', 0) % 7], vel=.5), e['t'], .45, (e.get('n', 0) % 3 - 1) * .4)
# resolve: D major strum + music box
for i, p in enumerate([50, 54, 57, 62, 66]):
    add(music, pluck('harp', p, vel=.6), 30.0 + i * .06, .5, -.3 + i * .15)
add(music, pluck('music_box', 86, vel=.55), 31.25, .45, .2)
add(music, pluck('music_box', 90, vel=.45), 32.5, .4, -.2)

# ---- frame drum on downbeats (grading, buildings) ----
for t0, t1 in ((12.5, 17.5), (25.0, 30.0)):
    tt = t0
    while tt < t1 - 1e-6:
        d = thump(.9, 62).astype(np.float32).copy()
        skin = .25 * hp(bp(noise(.12), 200, 900), 150) * env_exp(.12, .03)
        d[:len(skin)] += skin[:len(d)]
        add(music, d, tt, .3, 0)
        tt += BAR / 2

# ---- foley ----
air = hp(lp(brown(DUR + .5), 2600), 300)
air = norm(air, .12) * np.clip(np.minimum(t_(DUR + .5) / 1.5, (DUR + .5 - t_(DUR + .5)) / 2.0), 0, 1)
add(fx, air.astype(np.float32), 0, .5, 0)
for e in EV:
    t = e['t']; ty = e['type']
    if ty == 'line':
        sh = hp(noise(2.6), 3000) * np.sin(np.pi * np.clip(t_(2.6) / 2.6, 0, 1)) ** 2
        add(fx, norm(sh, .25).astype(np.float32), t, .35, 0)
        add(fx, thump(.5, 55), t, .22, 0)
    elif ty == 'whoosh':
        add(fx, whoosh(.9, .8), t, .5, 0)
    elif ty == 'clear':
        for k in range(22):
            tt = t + rng.uniform(0, 2.6)
            c = bp(noise(.09), rng.uniform(250, 600), 2400) * env_exp(.09, .02)
            add(fx, norm(c, .5).astype(np.float32), tt, .25, rng.uniform(-.6, .6))
    elif ty == 'grade_on':
        d = 4.4; tt = t_(d)
        eng = lp(brown(d), 160) * (0.7 + 0.3 * np.sin(2 * np.pi * 17 * tt)) + .3 * lp(noise(d), 90)
        eng = norm(eng, .7) * np.clip(np.minimum(tt / .6, (d - tt) / .8), 0, 1)
        add(fx, hp(eng, 45).astype(np.float32), t, .28, 0)
    elif ty == 'water':
        d = 1.1; w = bp(noise(d), 300, 1100) * np.sin(np.pi * np.clip(t_(d) / d, 0, 1)) ** 2
        add(fx, norm(w, .35).astype(np.float32), t, .3, (e.get('n', 0) % 3 - 1) * .5)
    elif ty == 'road_on':
        add(fx, thump(.9, 48), t, .35, 0)
    elif ty == 'dig':                          # excavator: engine under load, bucket scrapes, two thumps
        d = 1.6; tt = t_(d); n = e.get('n', 0)
        eng = hp(lp(brown(d), 260), 60) * (0.65 + 0.35 * np.sin(2 * np.pi * 13 * tt))
        scr = bp(noise(d), 500, 1800) * np.clip(np.sin(2 * np.pi * 1.4 * tt), 0, 1) ** 3
        y = norm(eng, .6) + .35 * norm(scr, .6)
        y *= np.clip(np.minimum(tt / .2, (d - tt) / .4), 0, 1)
        add(fx, y.astype(np.float32), t, .32, (n % 3 - 1) * .5)
        add(fx, thump(.6, 70), t + .35, .2, 0); add(fx, thump(.5, 65), t + 1.05, .18, 0)
    elif ty == 'pave':                         # paver and roller hum along the road
        d = 2.8; tt = t_(d)
        hum = hp(lp(brown(d), 240), 70) * (0.7 + 0.3 * np.sin(2 * np.pi * 9 * tt)) + .25 * bp(noise(d), 900, 2600)
        hum = norm(hum, .55) * np.clip(np.minimum(tt / .4, (d - tt) / .6), 0, 1)
        add(fx, hum.astype(np.float32), t, .3, 0)
    elif ty == 'tick':
        add(fx, click(1.3 + .05 * e.get('n', 0), .6), t, .3, .3 * np.sin(e.get('n', 0)))
    elif ty == 'rise':
        n = e.get('n', 0)
        add(fx, pluck('upright_bass_pizz', [50, 53, 57, 55, 50, 57, 62, 57][n % 8], vel=.6), t, .45, (n % 3 - 1) * .4)
        add(fx, thump(.5, 70), t, .3, 0)
    elif ty == 'phase':
        add(fx, ding(.25), t, .08, .4)

# ---- the two silences: duck everything but the air ----
def duck(buf, a, b, depth=.08, ramp=.08):
    s, e = int(a * SR), int(b * SR); r = int(ramp * SR)
    g = np.ones(len(buf), np.float32)
    g[s:e] = depth
    g[max(s - r, 0):s] = np.linspace(1, depth, s - max(s - r, 0))
    g[e:e + r] = np.linspace(depth, 1, min(r, len(g) - e))
    buf *= g[:, None]
duck(music, 12.22, 12.5); duck(music, 24.42, 25.0)

music = np.stack([compress(music[:, c], thr=.3, ratio=2.5) for c in (0, 1)], 1)   # sfx.compress is mono
# keep 20-120 Hz about 3 dB under the rest (small speakers)
music = np.stack([hp(music[:, c], 130, 2) for c in (0, 1)], 1)
fx = fx - 0.6 * np.stack([lp(fx[:, c], 120, 2) for c in (0, 1)], 1)
mix = music * .9 + fx * .8
def _bal(x):
    m = x.mean(1); lo = np.mean(sosfilt_(m, 'lo') ** 2); hi = np.mean(sosfilt_(m, 'hi') ** 2)
    return 10 * np.log10(lo / hi + 1e-12)
from scipy.signal import butter as _b, sosfilt as _sf
def sosfilt_(m, k): return _sf(_b(4, [20, 120] if k == 'lo' else 120, 'band' if k == 'lo' else 'high', fs=SR, output='sos'), m)
print('low-end vs rest: music %.1f dB, fx %.1f dB, mix %.1f dB' % (_bal(music), _bal(fx), _bal(mix)))
mix = mix / max(np.abs(mix).max(), 1e-6) * .7
mix = np.stack([limit(mix[:, c], .9) for c in (0, 1)], 1)
os.makedirs(os.path.join(HERE, 'out'), exist_ok=True)
sf.write(os.path.join(HERE, 'out', 'mix.wav'), mix[:int((DUR + .3) * SR)], SR, subtype='FLOAT')
print('mix.wav', round(len(mix) / SR, 2), 's')
