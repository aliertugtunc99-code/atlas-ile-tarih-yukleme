"""Neon Heart: neon damarlardan orulmus kalp durur, sessizlikte dagilir, patlamada geri doner.
12.63 sn = 95 BPM'de 5 olcu, dongu, 1080x1920, SESSIZ (sarki telefondan eklenir: patlama tam 5.05. saniyede).
python3 neon_heart.py cikti.mp4  |  python3 neon_heart.py kare.png 5.3"""
import re, subprocess, sys
from multiprocessing import Pool
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

W, H, FPS, BEAT = 1080, 1920, 30, 60 / 95
BAR = 4 * BEAT; T = 5 * BAR; CUT, SUS, DROP = BAR, 2 * BAR - .45, 2 * BAR; KARE = round(T * FPS)
R = np.random.default_rng(95)
def ease(t, a, b): x = np.clip((t - a) / (b - a), 0, 1); return x * x * (3 - 2 * x)

# --- on screen ---
def pulse(t):
    """Lub-dub. 95 times a minute."""
    p = (t % BEAT) / BEAT
    lub = np.exp(-((p - .06) / .07) ** 2)
    dub = np.exp(-((p - .36) / .09) ** 2)
    return lub + .45 * dub

def muscle(u, a):
    """A cone that learned to twist."""
    low = np.clip((u - .28) / .72, 0, 1)
    top = np.clip((.28 - u) / .42, 0, 1)
    r = .84 * (1 - low ** 1.9) ** .60
    r = r * np.sqrt(1 - top ** 2)
    seam = a - 1.25 + .5 * u            # the groove
    r = r * (1 - .07 * np.exp(-(seam / .16) ** 2))
    x = r * np.cos(a) + .52 * u ** 1.3 - .06
    y = .62 - 1.90 * u
    return x, y, .84 * r * np.sin(a) + .16 * u

def beat(x, y, z, p):
    """Squeeze, twist, let go."""
    s = 1 + .075 * p
    k = .10 * p * np.clip(.6 - y, 0, 2)
    c, n = np.cos(k), np.sin(k)
    x, z = x * c - z * n, x * n + z * c
    return s * x, s * y, s * z

def flow(s, t):
    """Every beat sends light outward."""
    p = (t % BEAT) / BEAT
    d = (s / 1.9 - p) % 1
    return .60 + 2.4 * np.exp(-(d / .13) ** 2)

def ecg(x, t0):
    """One spike, running both ways."""
    p = t0 - np.abs(x) / 1150
    y = np.exp(-(p / .022) ** 2)
    y = y - .38 * np.exp(-((p - .055) / .022) ** 2)
    return y + .16 * np.exp(-((p - .21) / .05) ** 2)
# --- end ---

# ---- geometri: her parca (x, y, z, parlaklik, akis yolu s, sinif)  sinif: 0 kas 1 kulakcik 2 atar 3 toplar 4 koroner atar 5 koroner toplar 6/7 agac
P = []
def ekle(x, y, z, g, s, sinif): n = len(x); P.append([np.broadcast_to(np.asarray(q, float), n).copy() for q in (x, y, z, g, s, sinif)])
def tel(n, k, kal=.006): return (R.integers(0, k, n) + R.normal(0, kal * k / 6.283, n)) / k * 6.283

n = 125000; u = R.random(n) ** .9; a = tel(n, 46) + 1.15 * u; x, y, z = muscle(u, a); ekle(x, y, z, np.full(n, .62), u + .2, 0)
n = 40000; u = R.random(n); a = R.random(n) * 6.283; x, y, z = muscle(u, a); ekle(x, y, z, .34, u + .2, 0)
n = 16000; u = (R.integers(1, 9, n) + R.normal(0, .012, n)) / 9; a = R.random(n) * 6.283; x, y, z = muscle(u, a); ekle(x, y, z, .42, u + .2, 0)

def elips(n, m, r, eg, sinif):
    a, q = tel(n, 26), np.arccos(R.uniform(-1, 1, n)); k = R.random(n) < .25; a[k] = R.random(k.sum()) * 6.283
    boz = 1 + .07 * np.sin(5 * q + 2 * a); x, y, z = r[0] * np.sin(q) * np.cos(a) * boz, r[1] * np.cos(q) * boz, r[2] * np.sin(q) * np.sin(a) * boz
    c, s = np.cos(eg), np.sin(eg); ekle(m[0] + x * c - y * s, m[1] + x * s + y * c, m[2] + z, np.where(k, .28, .62), .25 + .3 * q / 3.14, sinif)
elips(30000, (-.60, .40, .10), (.36, .50, .40), .12, 1); elips(17000, (.62, .52, .02), (.30, .24, .32), -.5, 1)

def egri(noktalar, m=220):
    p = np.array(noktalar, float); t = np.linspace(0, len(p) - 1, m); i = np.clip(t.astype(int), 0, len(p) - 2); f = (t - i)[:, None]; q = np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]]); a, b, c, d = q[i], q[i + 1], q[i + 2], q[i + 3]
    return .5 * (2 * b + (c - a) * f + (2 * a - 5 * b + 4 * c - d) * f ** 2 + (3 * b - a - 3 * c + d) * f ** 3)
def boru(n, yol, r0, r1, sinif, s0=.1, k=11):
    c = egri(yol); d = np.gradient(c, axis=0); d /= np.linalg.norm(d, axis=1, keepdims=True); e1 = np.cross(d, [0, 0, 1.]); e1 /= np.linalg.norm(e1, axis=1, keepdims=True) + 1e-9; e2 = np.cross(d, e1)
    uz = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]; i = np.minimum((R.random(n) * len(c)).astype(int), len(c) - 2); f = R.random(n)[:, None]; m = c[i] * (1 - f) + c[i + 1] * f; w = i / len(c)
    h = R.random(n); a = tel(n, k) + 1.4 * w; g = np.full(n, .85); a[h < .22] = R.random((h < .22).sum()) * 6.283; g[h < .22] = .35
    ag = h > .93; i[ag] = len(c) - 2; m[ag] = c[-1]; w[ag] = 1; a[ag] = R.random(ag.sum()) * 6.283; g[ag] = 1.5                 # agiz halkasi
    r = (r0 + (r1 - r0) * w)[:, None]; p = m + r * (np.cos(a)[:, None] * e1[i] + np.sin(a)[:, None] * e2[i]); ekle(*p.T, g, s0 + uz[i], sinif); return c[-1], d[-1], s0 + uz[-1]
UC = []
boru(24000, [(.04, .40, .08), (-.08, .92, .10), (.10, 1.36, -.04), (.46, 1.30, -.26), (.62, .92, -.44), (.60, .30, -.60)], .215, .16, 2)
for q in ([(-.02, 1.30, .02), (-.12, 1.58, .03), (-.20, 1.88, 0)], [(.17, 1.38, -.08), (.18, 1.62, -.08), (.16, 1.96, -.1)], [(.36, 1.34, -.18), (.44, 1.58, -.18), (.56, 1.84, -.2)]): UC.append((boru(6500, q, .072, .060, 2, .95, 7), 6))
boru(15000, [(.16, .34, .50), (.20, .72, .46), (.26, 1.00, .20)], .19, .17, 3)
UC.append((boru(10000, [(.26, .98, .22), (.58, 1.10, .02), (1.02, 1.06, -.08)], .14, .10, 3, .7), 7)); UC.append((boru(9000, [(.20, .98, .05), (-.40, 1.04, -.18), (-1.02, 1.00, -.20)], .13, .10, 3, .7), 7))
UC.append((boru(15000, [(-.60, .55, .02), (-.55, 1.02, .0), (-.50, 1.72, -.05)], .145, .13, 3, .2), 7)); UC.append((boru(9000, [(-.50, .05, -.18), (-.52, -.45, -.30), (-.50, -.92, -.34)], .14, .12, 3, .2), 7))
for q in ([(.72, .52, -.22), (.92, .60, -.28), (1.16, .62, -.3)], [(.74, .34, -.22), (.94, .34, -.28), (1.16, .28, -.3)]): UC.append((boru(4500, q, .075, .06, 2, .5, 7), 6))

def koroner(u0, a0, yu, ya, uzun, sev, s, sinif):
    """Kas yuzeyinde (u, a) uzayinda dallanan damar."""
    m = max(6, int(uzun * 26)); uu, aa, ss = [u0], [a0], [s]
    for i in range(m):
        ya += R.normal(0, .10); yu += R.normal(0, .05); d = uzun / m; uu.append(uu[-1] + yu * d); aa.append(aa[-1] + ya * d); ss.append(ss[-1] + d)
        if sev < 4 and i > 1 and R.random() < (.26, .20, .14, 0)[sev]: koroner(uu[-1], aa[-1], yu * .7 + .28, ya + R.choice([-1, 1]) * R.uniform(.9, 1.8), uzun * (1 - i / m) * R.uniform(.55, .9) + .10, sev + 1, ss[-1], sinif)
        if not .03 < uu[-1] < .97: break
    uu, aa, ss = map(np.array, (uu, aa, ss)); k = int(uzun * 2600 * (1 - .15 * sev)) + 60; w = R.random(k) * (len(uu) - 1); j = np.arange(len(uu)); q = np.interp(w, j, uu); b = np.interp(w, j, aa); kal = .012 / (1 + sev)
    x, y, z = muscle(np.clip(q + R.normal(0, kal * .5, k), .01, .99), b + R.normal(0, kal, k)); ekle(x * 1.025, y * 1.01, z * 1.03 + .01, 2.1 / (1 + .45 * sev), np.interp(w, j, ss), sinif)
koroner(.06, 1.30, .95, -.45, .92, 0, .15, 4); koroner(.08, 1.45, .25, 1.3, 1.0, 0, .15, 4); koroner(.10, 1.1, .35, -1.7, 1.0, 0, .15, 4); koroner(.12, 2.5, .8, .3, .8, 1, .3, 4)
koroner(.10, 1.05, .85, -.3, .85, 1, .2, 5); koroner(.15, 2.1, .8, .5, .8, 1, .3, 5); koroner(.15, .3, .8, -.3, .8, 1, .3, 5); koroner(.1, 4.2, .9, .3, .9, 1, .3, 4); koroner(.1, 5.2, .9, -.3, .9, 1, .3, 5)
NK = sum(len(q[0]) for q in P)                                                                 # kalbin nokta sayisi

def agac(p, d, uz, sev, s, sinif):
    """Kalpten disari buyuyen damar agaci: butun ekrani kaplar."""
    m = 14; c = [p]
    for i in range(m):
        dis = np.array([p[0] * 1.0, p[1] - .25, 0]); dis /= np.linalg.norm(dis) + 1e-9; d = d + .05 * dis + R.normal(0, .10, 3) * [1, 1, .4]; d[2] -= .02 * (c[-1][2] + .9); d /= np.linalg.norm(d); c.append(c[-1] + d * uz / m)
    c = np.array(c); k = int(uz * 2300 / (1 + .28 * sev)); w = R.random(k) * m; j = np.arange(m + 1); q = np.stack([np.interp(w, j, c[:, i]) for i in range(3)], 1) + R.normal(0, .013 / (1 + .7 * sev), (k, 3)); ekle(*q.T, 1.25 / (1 + .33 * sev), s + w / m * uz, sinif)
    if sev < 8 and abs(c[-1][0]) < 2.5 and -2.1 < c[-1][1] < 2.7:
        dik = np.array([-d[1], d[0], 0]); ac = R.uniform(.34, .78)
        for yon in (-1, 1): agac(c[-1], (d + yon * ac * dik) / np.linalg.norm(d + yon * ac * dik), uz * R.uniform(.72, .96), sev + 1, s + uz, sinif)
for (p, d, s), sf in UC: agac(p, d, .50, 1, s, sf)
agac(np.array([.60, .1, -.62]), np.array([.25, -1., 0]), .8, 0, 1.6, 6); agac(np.array([-.50, -.92, -.34]), np.array([-.3, -1., 0]), .6, 0, 1.2, 7)

X0, Y0, Z0, G0, S0, SF = (np.concatenate([q[i] for q in P]) for i in range(6)); SF = SF.astype(int); N = len(X0); KALP = np.arange(N) < NK; AGAC = ~KALP
JX, JY = R.uniform(-.5, .5, (2, N)); R1, R2, R3 = R.random((3, N)); RN = R.normal(0, 1, (3, N)); SMAX = S0[AGAC].max()
BAG = np.where(KALP, 1, 1 - .75 * ease(np.hypot(X0, Y0 - .3), 1.3, 2.4))               # agac: kokte kalple birlikte doner, uzakta sakin
YAMA = .5 + .25 * np.sin(4.1 * X0 + 2 * Y0) + .25 * np.sin(5.3 * Y0 - 3 * Z0 + 1)               # dagilma yama yama
_v = R.normal(0, 1, (3, N)); _v /= np.linalg.norm(_v, axis=0); UZAK = _v * R.uniform(1.6, 3.4, N); UZAK[2] *= .5

RENKLER = np.array([  # sinif basina iki uc renk (s ile gecis) x 3 palet
 [[(1, .04, .20), (.95, .06, .62)], [(1, .10, .30), (.95, .10, .55)], [(1, .14, .22), (1, .35, .45)], [(.10, .38, 1), (.15, .85, 1)], [(1, .42, .16), (1, .70, .45)], [(.15, .60, 1), (.35, .95, 1)], [(1, .10, .28), (.80, .12, .90)], [(.12, .45, 1), (.45, .25, 1)]],
 [[(.12, .22, 1), (.45, .12, 1)], [(.10, .40, 1), (.30, .20, 1)], [(.10, .80, 1), (.40, 1, 1)], [(.60, .20, 1), (.90, .35, 1)], [(.35, 1, .95), (.80, 1, 1)], [(.90, .30, 1), (1, .55, 1)], [(.05, .65, 1), (.20, .25, 1)], [(.55, .15, 1), (.90, .20, .9)]],
 [[(1, .22, .03), (1, .06, .22)], [(1, .32, .05), (1, .12, .15)], [(1, .62, .12), (1, .85, .35)], [(1, .12, .42), (1, .35, .55)], [(1, .85, .30), (1, 1, .75)], [(1, .30, .50), (1, .60, .60)], [(1, .50, .06), (1, .15, .15)], [(1, .10, .40), (.80, .10, .70)]]], float)
_w = np.where(AGAC, np.clip(S0 / SMAX, 0, 1), np.clip(S0 / 1.3, 0, 1))[:, None]; RP = [RENKLER[i, SF, 0] * (1 - _w) + RENKLER[i, SF, 1] * _w for i in range(3)]
def renk(t):
    c = RP[0].copy()
    for bas, i in ((DROP + BAR, 1), (DROP + 2 * BAR, 2), (T - 2 * BEAT, 0)):
        if t > bas: m = np.clip((t - bas - .16 * S0) / .16, 0, 1)[:, None]; c += (RP[i] - c) * m
    return c

F, CX, CY = 1800, 540, 670
def anahtar(t, *kv): a = np.array(kv, float); i = max(0, min(np.searchsorted(a[:, 0], t, "right") - 1, len(a) - 2)); return a[i, 1] + (a[i + 1, 1] - a[i, 1]) * ease(t, a[i, 0], a[i + 1, 0])
def izdus(x, y, z, uz): d = np.maximum(uz - z, .4); return CX + F * x / d, CY - F * (y - .32) / d, d
def serp(buf, X, Y, c, g):
    ix, iy = np.floor(X).astype(int), np.floor(Y).astype(int); m = (ix >= 0) & (ix < W) & (iy >= 0) & (iy < H) & (g > .002); j = iy[m] * W + ix[m]
    for k in range(3): buf[..., k] += np.bincount(j, c[m, k] * g[m], H * W).reshape(H, W)
def bul(a, r, o):
    k = max(1., float(a.max())); q = Image.fromarray((np.clip(a / k, 0, 1) ** .5 * 255).astype(np.uint8))
    if o > 1: q = q.resize((W // o, H // o), Image.BOX)
    q = q.filter(ImageFilter.GaussianBlur(r / o))
    if o > 1: q = q.resize((W, H), Image.BICUBIC)
    return (np.asarray(q).astype(np.float32) / 255) ** 2 * k
YY = np.arange(H, dtype=np.float32)[:, None]; XX = np.arange(W, dtype=np.float32)[None]
VURUS = [k * BEAT for k in range(-3, 20) if (k * BEAT < CUT - .01 or k * BEAT > DROP - .01)]

def sahne(t):
    buf = np.zeros((H, W, 3), np.float32); canli = t < CUT + .30 or t >= DROP; patla = np.exp(-max(0, t - DROP) * 2.8) * (t >= DROP)
    ol = ease(t, CUT, CUT + .9) * (t < DROP); guc = 1. if t < CUT else (1.35 + .5 * patla if t >= DROP else 0.)
    guc = guc + (1 - guc) * ease(t, T - BAR, T) if t >= DROP else guc; p = pulse(t) * guc if t < CUT or t >= DROP else pulse(t) * (1 - ease(t, CUT, CUT + .30)) * .5
    uz = anahtar(t, (0, 6.3), (CUT, 6.0), (SUS, 6.8), (DROP - .04, 6.7), (DROP + .10, 5.5), (DROP + 1.6, 7.0), (DROP + BAR * 2, 6.8), (T, 6.3)) - .10 * p; x, y, z = beat(X0, Y0, Z0, p * BAG)
    don = .42 * np.sin(2 * np.pi * t / T) + .30 * np.sin(4 * np.pi * t / T); don = don * BAG; c, s = np.cos(don), np.sin(don); x, z = x * c + z * s, -x * s + z * c
    g = G0 * flow(S0, t if canli else 0) * (1 + .5 * p); r = renk(t)
    # agac: kesilince kan kalbe cekilir, patlamada disari kosar
    if t < CUT: ga = .55
    elif t < DROP: ga = .55 * np.clip((SMAX * (1 - ease(t, CUT, CUT + 1.15)) - S0) / .3, 0, 1)
    else: on = (t - DROP) * 5.5; ga = np.clip((on - S0) / .25, 0, 1) * (1 + 3 * np.exp(-((on - S0) / .35) ** 2)) * (1.05 - .5 * ease(t, T - BAR, T))
    g = np.where(AGAC, g * ga * 1.7, g)
    if CUT < t < DROP:
        # sonme ve dagilma
        kul = np.array([.35, .50, .85]); r = r + (kul - r) * (.75 * ol); tau = np.maximum(t - CUT - .25 - .95 * YAMA - .25 * R1, 0); g = np.where(KALP, g * (1 - .45 * ol) * np.exp(-(tau / .85) ** 2 * (.8 + R2)), g)
        x = x + tau * .16 * RN[0] + .30 * tau * np.sin(2.2 * y + 1.5 * t); y = y - (.10 + .75 * R3) * tau ** 2 + .05 * tau * RN[1]; z = z + tau * .16 * RN[2]
        if t > DROP - .27:                                                                     # sessizligin son aninda her yerden geri kosarlar
            q = (t - DROP + .27) / .27; ge = 1 - q ** 2.2; xx, yy, zz = X0 + UZAK[0] * ge, Y0 + UZAK[1] * ge * 1.4, Z0 + UZAK[2] * ge; x, y, z = (np.where(KALP, a, b) for a, b in ((xx, x), (yy, y), (zz, z))); r = np.where(KALP[:, None], RP[0], r); g = np.where(KALP, G0 * .30 * q ** 1.5, g)
    g = g * (1 + 1.6 * patla); X, Y, D = izdus(x, y, z, uz); katı = 1. if t < CUT + .2 or t >= DROP else (1 - ease(t, CUT + .2, CUT + 1.2)) * (t < DROP - .3)
    q = 6; w6, h6 = W // q, H // q; ix, iy = (X / q).astype(int), (Y / q).astype(int); ic = (X >= 0) & (ix < w6) & (Y >= 0) & (iy < h6); zb = np.full(w6 * h6, 1e9); m = ic & KALP & (SF < 4); np.minimum.at(zb, iy[m] * w6 + ix[m], D[m])
    ar = np.zeros(N); ar[ic] = np.clip((D[ic] - zb[iy[ic] * w6 + ix[ic]] - .07) / .09, 0, 1); g = g * (1 - np.where(AGAC, .97, .90) * ar * katı)
    olc = (5.7 / D) ** 1.1; serp(buf, X + JX, Y + JY, r, g * olc * .34)
    # EKG: merkezden iki yana kosan atim
    xs = np.linspace(-540, 540, 2161); yk = np.zeros_like(xs)
    for tb in VURUS:
        if -.05 < t - tb < 1.1: yk += ecg(xs, t - tb) * (1.5 if abs(tb - DROP) < .01 else 1) * np.exp(-np.abs(xs) / 900)
    ys = 670 - 40 - 215 * yk; L = np.r_[0, np.cumsum(np.hypot(np.diff(xs), np.diff(ys)))]; k = 26000; w = np.random.default_rng(int(t * FPS)).random(k) * L[-1]; ex, ey = np.interp(w, L, xs) + CX, np.interp(w, L, ys)
    duz = ease(t, CUT + .1, CUT + 1.0) * (t < DROP); ce = np.array([.25, 1, .75]) * (1 - duz) + np.array([1, .10, .16]) * duz; ge = np.full(k, L[-1] / 1080 * .55 * (.8 + .9 * duz * (.7 + .3 * np.sin(t * 9)) + 1.6 * patla)); ec = np.clip(1 - np.abs(ex - CX) / 560, 0, 1) ** .5
    jx, jy = np.clip(ex / q, 0, w6 - 1).astype(int), np.clip(ey / q, 0, h6 - 1).astype(int); ge = ge * ec * np.where((zb[jy * w6 + jx] < 1e8), 1 - .93 * katı, 1); serp(buf, ex, ey + np.random.default_rng(1).normal(0, 1.1, k), np.tile(ce, (k, 1)), ge)
    # sok halkalari
    for tb in VURUS:
        yas = t - tb
        if tb >= DROP - .01 and 0 <= yas < 1.0:
            ilk = tb < DROP + .01; n = 26000 if ilk else 9000; a = np.linspace(0, 6.283, n); rr = (1500 if ilk else 900) * yas ** .75 + (120 if ilk else 430); rr = rr + np.random.default_rng(2).normal(0, 1.5 + 9 * yas, n); serp(buf, CX + rr * np.cos(a), 610 + rr * np.sin(a), np.tile(r[0] * .6 + .4 * np.array([1, .5, .9]), (n, 1)), np.full(n, (2.6 if ilk else .55) * (1 - yas) ** 2 * (1 - ease(t, T - BAR, T - BEAT))))
    # kivilcimlar
    if DROP < t:
        n = 9000; rg = np.random.default_rng(4); a = rg.random(n) * 6.283; v = rg.random(n) ** 2 * 1500 + 150; bas = np.floor(rg.random(n) ** 2 * 9) * BEAT; yas = t - DROP - bas; ok = (yas > 0) & (yas < 1.4); rr = 170 + v * (1 - np.exp(-1.6 * yas)); serp(buf, CX + rr * np.cos(a), 610 + rr * np.sin(a) + 160 * np.maximum(yas, 0) ** 2, np.where(rg.random((n, 1)) < .5, [[1., .65, .35]], [[1., .25, .6]]), ok * 2.2 * np.exp(-np.maximum(yas, 0) * 2.6) * (1 - ease(t, T - BAR, T - BEAT)))
    return buf, p, patla

FONT = ImageFont.truetype("/usr/share/fonts/truetype/jetbrains-mono/JetBrainsMono-Regular.ttf", 28); BUYUK = ImageFont.truetype("/usr/share/fonts/truetype/jetbrains-mono/JetBrainsMono-Regular.ttf", 50)
KOD = open(__file__, encoding="utf-8").read().split("# --- on screen ---\n", 1)[1].split("\n# --- end ---", 1)[0].rstrip().split("\n"); TOP = np.cumsum([0] + [len(s) + 6 for s in KOD])
BOYA = re.compile(r'(?P<y>""".*?"""|#.*)|(?P<k>\b(?:def|return|if|else)\b)|(?P<s>(?<!\w)\.?\d+\.?\d*)|(?P<f>\b\w+(?=\())|(?P<o>[^\s\w]+)|(?P<w>\w+)')
RENK = {"y": (165, 150, 195), "k": (255, 80, 130), "s": (255, 195, 110), "f": (90, 225, 255), "o": (180, 165, 200), "w": (242, 234, 246)}
def yazi(t):
    im = Image.new("RGB", (W, H)); d = ImageDraw.Draw(im); akan = min(t, CUT + .35) + max(0, t - DROP); n = TOP[-1] * np.clip((akan + .7) / (T - DROP + CUT + .35 - .1), 0, 1)     # kalp durunca kod da durur
    on = min(len(KOD) - 1, np.searchsorted(TOP, n, "right") - 1); kay = max(0, on - 7 + np.clip((n - TOP[on]) / (TOP[on + 1] - TOP[on]) * 2.5, 0, 1) - 1); cw = FONT.getlength("m")
    f0 = ease(t, 0, .25) * (1 - ease(t, T - .5, T - .08)) * (1 - ease(t, CUT + .6, CUT + 1.2) + (t >= DROP)); tirnak = 0
    for i in range(int(kay), on + 1):
        yy = 1340 + (i - kay) * 42; f = f0 * np.clip(1 - (kay - i) * 1.4, 0, 1) * (1 if i == on else .82); s = KOD[i][:max(0, int(n - TOP[i]))]; ton = lambda c: tuple(int(v * f) for v in c); d.text((60, yy), f"{i + 1:2d}", font=FONT, fill=ton((110, 80, 125)))
        for m in BOYA.finditer(s): d.text((60 + (3.2 + m.start()) * cw, yy), m.group(), font=FONT, fill=ton(RENK[m.lastgroup]))
        if i == on and (canli := (t < CUT or t >= DROP or int(t * 5) % 2)): xx = 60 + (3.2 + len(s)) * cw; d.rectangle((xx + 2, yy + 4, xx + 16, yy + 34), fill=ton((255, 70, 120)))
    if CUT + 1.15 < t < DROP:                                                                  # karanlikta tek satir
        s = ">>> heart.restart()"; k = int(np.clip((t - CUT - 1.2) / 1.0, 0, 1) * len(s)); x0 = 540 - BUYUK.getlength(s) / 2; d.text((x0, 900), s[:k], font=BUYUK, fill=(255, 235, 242)); xx = x0 + BUYUK.getlength(s[:k])
        if k < len(s) or int(t * 7) % 2: d.rectangle((xx + 4, 908, xx + 30, 962), fill=(255, 60, 110))
    return np.asarray(im).astype(np.float32) / 255

def kare(i):
    t = i / KARE * T; L, p, patla = sahne(t); a = np.zeros((H, W, 3), np.float32) + np.array([.010, .004, .014], np.float32); sicak = np.exp(-((XX - CX) ** 2 + (YY - 610) ** 2) / 520 ** 2)[..., None]
    can = 1 - ease(t, CUT, CUT + .8) if t < DROP else 1; a += sicak * np.array([.075, .010, .040]) * (.5 + p) * can
    for c in range(3): k = L[..., c]; a[..., c] += .95 * k + .60 * bul(k, 1.6, 1) + .62 * bul(k, 11, 4) + .80 * bul(k, 46, 8)
    a = 1 - np.exp(-1.6 * a); a += patla ** 2 * .42 * np.exp(-((XX - CX) ** 2 + (YY - 610) ** 2) / 620 ** 2)[..., None] * np.array([1, .62, .80])
    kod = yazi(t); pan = np.clip((YY - 1280) / 70, 0, 1) * np.clip((1750 - YY) / 90, 0, 1); a = a * (1 - .74 * pan[..., None]); a = np.where(kod.max(2, keepdims=True) > 0, np.maximum(a * .35, kod), a)
    a = a * (1 - .30 * (((XX - 540) / 800) ** 2 + ((YY - 800) / 1300) ** 2))[..., None] + np.random.default_rng(i).normal(0, .006, (H, W, 1)); return (np.clip(a, 0, 1) * 255).astype(np.uint8).tobytes()

if __name__ == "__main__":
    cikti = sys.argv[1]
    if cikti.endswith(".png"): Image.frombytes("RGB", (W, H), kare(int(float(sys.argv[2]) / T * KARE))).save(cikti); sys.exit()
    ff = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-crf", "18", "-preset", "veryfast",
        "-maxrate", "22M", "-bufsize", "40M", "-pix_fmt", "yuv420p", "-movflags", "+faststart", cikti], stdin=subprocess.PIPE)
    with Pool(4) as p:
        for b in p.imap(kare, range(KARE), chunksize=4): ff.stdin.write(b)
    ff.stdin.close(); sys.exit(ff.wait())
