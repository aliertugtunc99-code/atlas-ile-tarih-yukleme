"""Neon Lale icin ozgun, ruya gibi indie gitar parcasi (15 sn, 96 bpm, Mi major).
Hicbir sarkidan ses ya da melodi alinmadi. Kullanim: python3 lale_gitar.py cikti.wav"""
import sys, wave
import numpy as np
SR, SURE, VUR = 44100, 15.0, .625
N = int(SR * SURE); T = np.arange(N) / SR; R = np.random.default_rng(12)
hz = lambda m: 440 * 2 ** ((m - 69) / 12)

def koy(h, bas, s, g=1.):
    i = max(0, int(bas * SR)); s = s[:max(0, N - i)]; h[i:i + len(s)] += s * g

def tel(m, sn, parlak=.5):
    """Karplus-Strong: gercekci tel tinisi. Kesirli gecikme akordu tutturur."""
    n = int(sn * SR); f = hz(m); g = SR / f - .5; p = int(g); fr = g - p
    y = np.zeros(n + p + 2); u = R.uniform(-1, 1, p + 2)
    for _ in range(int(1 + 5 * (1 - parlak))): u = .5 * (u + np.roll(u, 1))
    y[:p + 2] = u - u.mean(); k = .9965
    for b in range(p + 2, len(y), p):                    # blok blok, hizli
        e = min(b + p, len(y)); i = np.arange(b, e)
        a = (1 - fr) * y[i - p] + fr * y[i - p - 1]; c = (1 - fr) * y[i - p - 1] + fr * y[np.maximum(i - p - 2, 0)]
        y[b:e] = k * .5 * (a + c)
    y = y[:n]; y = y / (np.abs(y).max() + 1e-9); z = np.arange(n) / SR
    return y * np.clip((sn - z) / .15, 0, 1) * np.clip(z / .002, 0, 1)

def koro(s, faz):
    d = (.011 + .0028 * np.sin(2 * np.pi * .7 * T + faz)) * SR
    return .7 * s + .6 * np.interp(np.arange(N) - d, np.arange(N), s)

def yanki(s, sn=2.6, g=.45):
    n = int(sn * SR); ir = np.convolve(R.standard_normal(n), np.ones(8) / 8, "same") * np.exp(-np.arange(n) / SR * 2.6)
    ir /= np.sqrt((ir ** 2).sum()); L = 1 << 20
    return s + g * np.fft.irfft(np.fft.rfft(s, L) * np.fft.rfft(ir, L), L)[:N]

AKOR = [(45, (57, 61, 64, 68)), (44, (56, 59, 63, 66)), (37, (56, 61, 64, 68)), (45, (57, 61, 64, 71)), (47, (59, 63, 66, 68)), (40, (56, 59, 64, 71))]
git, eko, bas, dav, ped = (np.zeros(N) for _ in range(5))
for j, (kok, us) in enumerate(AKOR):
    b0 = j * 4 * VUR
    if j < 5:
        for k, i in enumerate((0, 2, 1, 3, 2, 1, 3, 2)):
            koy(git, b0 + k * VUR / 2 + R.normal(0, .004), tel(us[i], 1.7, .55), .20 + .05 * (k % 4 == 0))
    else:
        for k, m in enumerate(us): koy(git, b0 + k * .035, tel(m, 2.5, .55), .30)          # son akor
    z = np.clip((T - b0 + .4) / .8, 0, 1) * np.clip((b0 + 2.9 - T) / .8, 0, 1)
    for m in us: ped += sum(np.sin(2 * np.pi * hz(m + d) * T + m) + .25 * np.sin(4 * np.pi * hz(m + d) * T) for d in (-.05, .05)) * z * .018
    if j >= 1:
        for v, u in ((0, 1.4), (1.5, .45), (2, 1.), (3, .9)) if 1 < j < 5 else ((0, 3.6),):
            x = np.arange(int(u * VUR * SR)) / SR; f = hz(kok)
            koy(bas, b0 + v * VUR, (np.sin(2 * np.pi * f * x) + .35 * np.sin(4 * np.pi * f * x) + .12 * np.sin(6 * np.pi * f * x)) * np.exp(-x * 1.6) * np.clip(x / .008, 0, 1) * np.clip((u * VUR - x) / .05, 0, 1), .26)
for b, m, u in ((9, 76, 1), (10, 75, 1), (11, 73, 1), (12, 71, 2.5), (15, 73, 1), (16, 75, 1.5), (17.5, 78, .5), (18, 80, 2), (20, 76, 4)):
    koy(eko, b * VUR, tel(m, u * VUR + .6, .8), .24)                                       # lale acarken solo
x = np.arange(int(.4 * SR)) / SR; kick = np.sin(2 * np.pi * (50 * x + 5 * (1 - np.exp(-x * 30)))) * np.exp(-x * 11)
gur = R.standard_normal(len(x)); sn_ = (.35 * np.convolve(gur, np.ones(3) / 3, "same") + .5 * np.sin(2 * np.pi * 190 * x)) * np.exp(-x * 17)
hh = np.diff(R.standard_normal(2200), prepend=0) * np.exp(-np.arange(2200) / 330)
for b in range(8, 20):                                                                    # davul 5. saniyede girer
    koy(dav, b * VUR, kick if b % 2 == 0 else sn_, .42 if b % 2 == 0 else .34)
    for h in (0, .5): koy(dav, (b + h) * VUR, hh, .035 if h else .05)
    if b % 4 == 2: koy(dav, (b + .5) * VUR, kick, .28)
koy(dav, 20 * VUR, kick, .42)
gec = int(.75 * VUR * SR); eko2 = eko.copy()
for k in (1, 2, 3): eko2[k * gec:] += eko[:-k * gec] * .42 ** k
kan = []
for faz, a, b in ((0., 1., .8), (1.9, .85, 1.)):
    kan.append(yanki(koro(git, faz) * a + koro(eko2, faz + 1) * b + ped) + bas + yanki(dav, 1.2, .12))
S = np.tanh(np.stack(kan, 1) * 1.15) * np.clip((SURE - T) / 1.3, 0, 1)[:, None]; S = S / np.abs(S).max() * .85
with wave.open(sys.argv[1], "wb") as w:
    w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR); w.writeframes((S * 32767).astype("<i2").tobytes())
