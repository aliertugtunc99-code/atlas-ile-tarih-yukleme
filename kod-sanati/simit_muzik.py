"""Simit filminin ozgun muzigi ve ses efektleri: 3/4 vals, Sol major, 30 sn. Disaridan ses yok."""
import sys, wave
import numpy as np
SR, SURE = 44100, 30.; N = int(SR * SURE); T = np.arange(N) / SR; R = np.random.default_rng(4); hz = lambda m: 440 * 2 ** ((m - 69) / 12)
M, E = np.zeros((N, 2)), np.zeros((N, 2)); OL = 1.875; V = OL / 3
def koy(h, b, s, g=1., p=.5):
    i = max(0, int(b * SR)); s = s[:max(0, N - i)]; h[i:i + len(s), 0] += s * g * (1 - p) * 1.4; h[i:i + len(s), 1] += s * g * p * 1.4
def tel(m, sn, parlak=.5):
    n = int(sn * SR); g = SR / hz(m) - .5; p = int(g); fr = g - p; y = np.zeros(n + p + 2); u = R.uniform(-1, 1, p + 2)
    for _ in range(int(1 + 5 * (1 - parlak))): u = .5 * (u + np.roll(u, 1))
    y[:p + 2] = u - u.mean()
    for b in range(p + 2, len(y), p):
        i = np.arange(b, min(b + p, len(y))); y[i] = .4982 * ((1 - fr) * y[i - p] + y[i - p - 1] + fr * y[np.maximum(i - p - 2, 0)])
    y = y[:n]; z = np.arange(n) / SR; return y / (np.abs(y).max() + 1e-9) * np.clip((sn - z) / .1, 0, 1)
def pizz(m, g=1.): x = np.arange(int(.35 * SR)) / SR; return g * (np.sin(6.283 * hz(m) * x) + .4 * np.sin(12.566 * hz(m) * x)) * np.exp(-x * 13) * np.clip(x / .003, 0, 1)
def yay(m, sn): x = np.arange(int(sn * SR)) / SR; f = hz(m) * x + .004 * np.sin(33 * x) * np.clip(x, 0, 1); return sum(np.sin(6.283 * k * f) / k ** 1.8 for k in range(1, 7)) * np.clip(x / .35, 0, 1) * np.clip((sn - x) / .4, 0, 1)
AK = [(43, 59, 62, 67), (38, 57, 60, 66), (43, 59, 62, 67), (38, 57, 60, 66), (40, 59, 64, 67), (36, 60, 64, 67), (45, 57, 60, 64), (35, 59, 63, 66), (40, 59, 64, 67), (36, 60, 64, 67), (43, 59, 62, 67), (38, 57, 62, 66), (40, 59, 64, 67), (36, 60, 64, 67), (38, 60, 62, 66), (43, 59, 62, 67)]
for j, (b, *u) in enumerate(AK):
    t = j * OL
    if j < 5: koy(M, t, pizz(b + 12), .30); [koy(M, t + k * V, pizz(m), .11, .3 + .4 * (k - 1)) for k in (1, 2) for m in u]
    else:
        koy(M, t, tel(b, 1.9, .4), .26 if j > 8 else .16)
        for k, m in enumerate((u[0], u[1], u[2], u[1], u[2])): koy(M, t + (k + 1) * V / 2, tel(m, 1.4, .5), .17 if j > 8 else .10, .35 + .08 * k)
        for i, m in enumerate((b + 12, u[0], u[2])): koy(M, t - .1, yay(m, OL + .3), .030 if j > 8 else .016, .25 + .25 * i)
sinsi = [(1.25, 67), (1.56, 66), (1.875, 64), (2.5, 62), (2.8125, 64), (3.125, 66), (3.4375, 67), (3.75, 69), (4.0625, 70), (4.375, 71), (4.6875, 79)]     # kedi yaklasiyor
for t, m in sinsi: koy(M, t, pizz(m + 12), .16, .7)
ezgi = [(10, 0, 71, 2), (10, 2, 74, 1), (11, 0, 73.99, 2), (11, 2, 72, 1), (12, 0, 71, 1.5), (12, 1.5, 69, .5), (12, 2, 67, 1), (13, 0, 72, 2), (13, 2, 76, 1), (14, 0, 74, 1), (14, 1, 72, 1), (14, 2, 69, 1), (15, 0, 67, 3), (9, 0, 67, 1), (9, 1, 69, 1), (9, 2, 72, 1)]
for j, v, m, u in ezgi: koy(M, j * OL + v * V, tel(round(m), u * V + .8, .75), .30, .55)
def marti(t, n=3, g=.13):                                                                              # martı cigligi
    for k in range(n): x = np.arange(int(.24 * SR)) / SR; f = 1500 - 1500 * x + 500 * np.sin(np.pi * x / .24); p = 6.283 * np.cumsum(f) / SR; koy(E, t + k * .30, np.tanh(2.2 * (np.sin(p) + .5 * np.sin(2 * p) + .3 * np.sin(3 * p))) * np.sin(np.pi * x / .24) ** .7, g, .35)
def miyav(t, a, b, sn, g=.12): x = np.arange(int(sn * SR)) / SR; q = x / sn; f = a + (b - a) * np.sin(np.pi * q) ** .8; p = 6.283 * np.cumsum(f) / SR; koy(E, t, sum(np.sin(k * p) * np.exp(-((k * f - 1100 - 500 * np.sin(np.pi * q)) / 700) ** 2) for k in range(1, 7)) * np.sin(np.pi * q) ** .6, g, .65)
def suzgec(s, a, b): q = np.fft.rfft(s); f = np.fft.rfftfreq(len(s), 1 / SR); return np.fft.irfft(q / (1 + (a / (f + 1)) ** 4) / (1 + (f / b) ** 4), len(s))
marti(.35, 2); marti(5.0, 3, .16); marti(6.9, 4, .10); miyav(4.75, 520, 760, .3); miyav(11.6, 560, 700, .75, .13); miyav(15.6, 420, 560, .5, .11); miyav(21.3, 600, 820, .35, .10)
yagm = suzgec(R.standard_normal(N), 700, 6500); yagm /= yagm.std(); E += (yagm * .040 * np.clip((T - 9.4) / 2, 0, 1) * (1 - .55 * np.clip((T - 26.5) / 3, 0, 1)) * (1 - .30 * np.clip((T - 17.2) / .8, 0, 1)))[:, None]
for t in np.sort(R.uniform(9.4, 29.5, 170)): x = np.arange(900) / SR; koy(E, t, np.sin(6.283 * R.uniform(1200, 3200) * x) * np.exp(-x * 260), .05 * R.random(), R.random())
x = np.arange(int(3.4 * SR)) / SR; g = suzgec(R.standard_normal(len(x)), 25, 150); koy(E, 10.45, g / g.std() * np.exp(-x * 1.3) * (1 + .5 * np.sin(x * 17)) * np.clip(x / .05, 0, 1), .15)                    # gok gurultusu
x = np.arange(int(.7 * SR)) / SR; g = suzgec(R.standard_normal(len(x)), 200, 1100); koy(E, 17.0, g / g.std() * np.sin(np.pi * x / .7) ** 2, .10)                                                       # kanat
for t in (24.1, 25.5, 25.85, 26.2, 26.6): x = np.arange(int(.09 * SR)) / SR; g = suzgec(R.standard_normal(len(x)), 900, 5000); koy(E, t, g / g.std() * np.exp(-x * 55), .13 if t < 25 else .05)            # citir
for t in (12.95, 15.5): koy(E, t, pizz(50), .35)
for i in range(6): koy(E, 13.0 + i * .33, pizz(88 + (i * 5) % 7), .05)
mir = suzgec(R.standard_normal(N), 60, 420); mir /= mir.std(); E += (mir * .035 * np.clip(np.sin(6.283 * 24 * T), 0, 1) * (.6 + .4 * np.sin(4 * T)) * np.clip((T - 26.4) / .8, 0, 1))[:, None]              # mirilti
L = 1 << 21; ns = 2 * SR
for k in (0, 1): ir = np.convolve(R.standard_normal(ns), np.ones(7) / 7, "same") * np.exp(-np.arange(ns) / SR * 3); ir /= np.sqrt((ir ** 2).sum()); M[:, k] += .28 * np.fft.irfft(np.fft.rfft(M[:, k], L) * np.fft.rfft(ir, L), L)[:N]
S = np.tanh((M * 1.25 + E) * 1.2) * np.clip((SURE - T) / .9, 0, 1)[:, None]; S = S / np.abs(S).max() * .85
with wave.open(sys.argv[1], "wb") as w: w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR); w.writeframes((S * 32767).astype("<i2").tobytes())
