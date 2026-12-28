"""Neon Tulip icin ozgun synthwave: 140 BPM, La minor, 8 olcu, dongu. Disaridan ses ya da melodi yok."""
import wave
import numpy as np

def muzik(yol, SURE, B):
    sr = 44100; n = int(sr * SURE); r = np.random.default_rng(7); hz = lambda m: 440 * 2 ** ((m - 69) / 12)
    L, Q, K, P = (np.zeros(n) for _ in range(4))                     # sol, sag, davul, pompalanan
    PL, PR = np.zeros(n), np.zeros(n)
    def koy(h, bas, s, g=1.):                                        # sona tasan ses basa sarar: dongu
        i = int(bas * sr) % n; j = (i + np.arange(len(s))) % n; np.add.at(h, j, s * g)
    def sup(s, a, b): q = np.fft.rfft(s); f = np.fft.rfftfreq(len(s), 1 / sr); return np.fft.irfft(q / (1 + (f / b) ** 4) * (f / a) ** 2 / (1 + (f / a) ** 2), len(s))
    def testere(f, x, kes): return sum(np.sin(2 * np.pi * f * h * x + h * .7) / h * np.exp(-(h * f / kes) ** 2) for h in range(1, max(2, min(40, int(kes * 2 / f)))))
    AK = [(45, (57, 60, 64)), (41, (57, 60, 65)), (48, (55, 60, 64)), (43, (55, 59, 62))] * 2
    for b, (kok, us) in enumerate(AK):
        t0 = b * 4 * B; x = np.arange(int((4 * B + .35) * sr)) / sr; z = np.clip(x / .06, 0, 1) * np.clip((x[-1] - x) / .35, 0, 1)
        kes = (700, 800, 1000, 1700, 2600, 2600, 3000, 2200)[b]
        for m in us + (us[0] + 12,):
            for det, sol in ((-.09, .85), (0, .5), (.09, .15)):
                s = testere(hz(m + det), x, kes) * z * .028; koy(PL, t0, s, sol * 2); koy(PR, t0, s, (1 - sol) * 2)
        for i in range(8 if b >= 4 else (0, 1, 2, 8)[b]):            # bas: sekizlik
            y = np.arange(int(B * .46 * sr)) / sr; s = testere(hz(kok - 12 + 12 * (i % 4 == 3)), y, 420 if b < 4 else 750) * np.clip(y / .004, 0, 1) * np.exp(-y * 5) * np.clip((y[-1] - y) / .02, 0, 1); koy(P, t0 + i * B / 2, s, .20)
        for i in range(16):                                          # arpej: onaltilik
            if b == 0 and i < 4: continue
            y = np.arange(int(.32 * sr)) / sr; m = (us + (us[0] + 12,))[(i * 3) % 4] + 12 + 12 * (i % 8 == 6); s = testere(hz(m), y, 1400 + 500 * b) * np.exp(-y * 11) * np.clip(y / .003, 0, 1); g = .045 + .006 * b; p = .5 + .35 * np.sin(i * 1.7)
            for k in range(3): koy(L, t0 + (i / 4 + .75 * k) * B, s, g * .42 ** k * (p if k % 2 else 1 - p) * 2); koy(Q, t0 + (i / 4 + .75 * k) * B, s, g * .42 ** k * (1 - p if k % 2 else p) * 2)
    for v, m, u in ((16, 76, 1.5), (17.5, 74, .5), (18, 72, 1), (19, 71, 1), (20, 69, 1.5), (21.5, 72, .5), (22, 77, 2), (24, 76, 1.5), (25.5, 74, .5), (26, 79, 1), (27, 76, 1), (28, 74, 1.5), (29.5, 71, .5), (30, 74, 1.9)):
        x = np.arange(int(u * B * sr)) / sr; f = hz(m + .12 * np.sin(2 * np.pi * 5.5 * x) * np.clip((x - .15) / .3, 0, 1)); fz = 2 * np.pi * np.cumsum(f) / sr
        s = sum(np.sin(h * fz) / h ** 1.25 for h in range(1, 9)) * np.clip(x / .012, 0, 1) * np.clip((x[-1] - x) / .06, 0, 1) * np.exp(-x * .8)
        for k in range(3): koy(L if k != 1 else Q, (v + .75 * k) * B, s, .085 * .38 ** k); koy(Q if k != 1 else L, (v + .75 * k) * B, s, .075 * .38 ** k)
    x = np.arange(int(.38 * sr)) / sr; kick = np.sin(2 * np.pi * (47 * x + 5.5 * (1 - np.exp(-x * 32)))) * np.exp(-x * 9); gur = r.standard_normal(len(x))
    alkis = sup(gur, 900, 7000) * np.exp(-x * 15) + .4 * np.sin(2 * np.pi * 185 * x) * np.exp(-x * 24); hh = sup(r.standard_normal(3000), 7000, 15000) * np.exp(-np.arange(3000) / 500)
    for v in range(16, 32):
        koy(K, v * B, kick, .62)
        if v % 2: koy(K, v * B, alkis, .30)
        koy(K, (v + .5) * B, hh, .20); koy(K, (v + .25) * B, hh, .07); koy(K, (v + .75) * B, hh, .09)
    for v in range(4, 12, 2): koy(K, v * B, kick, .30)
    for i in range(12): koy(K, (12 + i / 4 if i < 8 else 14 + (i - 8) / 8) * B, alkis, .05 + .012 * i)   # nakarata trampet
    y = np.arange(int(3.2 * sr)) / sr
    for a, g in ((B, .55), (16 * B, 1.)):                            # patlama
        koy(K, a, np.sin(2 * np.pi * (34 * y + 7 * (1 - np.exp(-y * 8)))) * np.exp(-y * 2.2), .45 * g); koy(K, a, sup(r.standard_normal(len(y)), 1500, 9000) * np.exp(-y * 2.4), .16 * g)
    m = int(4 * B * sr); q = np.arange(m) / m; koy(K, 11.75 * B, sup(r.standard_normal(m), 800, 8000) * q ** 3, .20); f = 200 * 2 ** (3 * q); koy(L, 11.75 * B, np.sin(2 * np.pi * np.cumsum(f) / sr) * q ** 2, .05); koy(Q, 11.75 * B, np.sin(2 * np.pi * np.cumsum(f * 1.006) / sr) * q ** 2, .05)
    T = np.arange(n) / sr; pompa = np.where(T >= 16 * B, 1 - .72 * np.exp(-((T % B) / B) * 5), 1.)
    ir = r.standard_normal((2, n)) * np.exp(-T * 2.6); ir /= np.sqrt((ir ** 2).sum(1, keepdims=True)); A = []
    for h, pd, i in ((L, PL, ir[0]), (Q, PR, ir[1])):
        s = h + pd * pompa * 1.25; y = np.fft.irfft(np.fft.rfft(s) * np.fft.rfft(i), n); A.append((s + .38 * y) * (.55 + .45 * pompa) + P * pompa + K)
    A = np.tanh(np.stack(A, 1) * 1.25); A = A / np.abs(A).max() * .88
    with wave.open(yol, "wb") as w: w.setnchannels(2); w.setsampwidth(2); w.setframerate(sr); w.writeframes((A * 32767).astype("<i2").tobytes())
