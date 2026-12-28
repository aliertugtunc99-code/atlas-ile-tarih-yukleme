"""Neon Tulip: 3B neon lale. 13.7 sn = 140 BPM'de 8 olcu, kusursuz dongu, 1080x1920.
python3 neon_tulip.py cikti.mp4 (yaninda -silent.mp4)  |  python3 neon_tulip.py kare.png 7.5"""
import re, subprocess, sys, wave
from multiprocessing import Pool
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

W, H, FPS, BEAT = 1080, 1920, 30, 60 / 140.15
T = 32 * BEAT; BAR = 4 * BEAT; DROP = 4 * BAR; KARE = round(T * FPS)
R = np.random.default_rng(140)

def ease(t, a, b):
    x = np.clip((t - a) / (b - a), 0, 1); return x * x * (3 - 2 * x)

# --- on screen ---
def petal(u, v, k, bloom):
    """Six petals, one equation."""
    cup = np.sin(2.92 * u ** .62) ** .8
    r = .47 * cup * (1 + .28 * bloom)
    r = r + .50 * bloom * u ** 3.5      # tips curl out
    r = r * (1 - .11 * (k % 2))         # inner, outer
    wide = .66 * np.sin(np.pi * u ** .72) ** .85
    a = k * np.pi / 3 + v * wide
    y = 1.38 * u * (1 - .15 * bloom * u * u)
    y = y - .07 * v * v * cup
    return r * np.cos(a), y, r * np.sin(a)

def leaf(u, v, k):
    """Two blades of light."""
    a = k * 2.7 + .5
    d = .95 * u ** 1.5
    w = v * .17 * np.sin(np.pi * u ** .65)
    x = d * np.cos(a) - w * np.sin(a)
    z = d * np.sin(a) + w * np.cos(a)
    return x, 1.5 * u - .62 * u ** 3 + .3 * w * v, z

def stem(u, strand):
    """Five wires, twisted together."""
    a = strand * 1.257 + 9 * u
    r = .034 + .02 * (1 - u) ** 6
    return r * np.cos(a), 1.35 * u, r * np.sin(a)

def shatter(x, y, z, e, t):
    """Let go. Become a storm."""
    far = .24 + .84 * Y0 ** 1.6 + R0 ** 3
    spin = ARM + 4.5 * Y0 + 5.2 * t / (.6 + far)
    sx, sz = far * np.cos(spin), far * np.sin(spin)
    mix = lambda a, b: a + (b - a) * e
    return mix(x, sx), mix(y, 3.1 * Y0), mix(z, sz)

def neon(u, wave):
    """Light runs through every vein."""
    flow = np.sin(np.pi * (u * 2 - wave)) ** 12
    return .55 + 1.9 * flow

def bloom_at(t):
    x = np.clip((t - DROP) / 1.5, 0, 1)
    snap = 1 - np.exp(-6 * x) * np.cos(7 * x)
    return snap if t > DROP else 1 - ease(t, .4, 1.3)
# --- end ---

# ---- noktalar: parca 0 sap, 1 yaprak, 2 tac yaprak, 3 erkek organ
def cizgiler(n, damar, kenar=.24, dolgu=.24):
    """u, v ve parlaklik: kenar borusu + damarlar + ince dolgu."""
    u = R.random(n); s = R.random(n); v = R.uniform(-1, 1, n); g = np.full(n, .30)
    d = s > kenar + dolgu; v[d] = (np.round((v[d] * .5 + .5) * damar) / damar * 2 - 1) * .93 + R.normal(0, .006, d.sum()); g[d] = .75
    k = s < kenar; v[k] = np.sign(v[k]) * (1 - np.abs(R.normal(0, .007, k.sum()))); g[k] = 1.75
    return u, v, g, k
NP, NS, NL, NO = 264000, 26000, 52000, 12000
pu, pv, pg, pk_ = cizgiler(NP, 12); pk = np.arange(NP) % 6
lu, lv, lg, lk_ = cizgiler(NL, 8); lk = np.arange(NL) % 2
su, ss = R.random(NS), R.integers(0, 5, NS)
ou, ok = R.random(NO) ** .7, np.arange(NO) % 6
PARCA = np.r_[np.zeros(NS), np.ones(NL), np.full(NP, 2), np.full(NO, 3)].astype(int); N = len(PARCA)
UU = np.r_[su, lu, pu, ou]; GG = np.r_[np.full(NS, 1.1), lg, pg, 1.2 + 3 * (ou > .9)]; KENAR = np.r_[np.zeros(NS, bool), lk_, pk_, np.zeros(NO, bool)]
KK = np.r_[ss, lk, pk, ok]
A0, R0, Y0, RR = R.random(N) * 6.283, R.random(N), R.random(N), R.random(N)
ARM = R.integers(0, 3, N) * 2.094 + R.normal(0, .22, N)
JX, JY = R.uniform(-.5, .5, (2, N))
GERI = np.where(PARCA == 0, 1.15 + .8 * UU, np.where(PARCA == 1, 1.7 + .8 * UU, 2.35 + .17 * KK + 1.0 * UU)) + .25 * RR

def bicim(t):
    b = bloom_at(t)
    p, l, s = petal(pu, pv, pk, b), leaf(lu, lv, lk), stem(su, ss)
    oa = ok * np.pi / 3 + .5; org = .03 + .17 * ou * (.4 + .6 * b); o = (org * np.cos(oa), .08 + .62 * ou, org * np.sin(oa))
    x, y, z = (np.concatenate([s[i], l[i], p[i] + (1.33 if i == 1 else 0), o[i] + (1.33 if i == 1 else 0)]) for i in range(3))
    salla = lambda y: .055 * y * np.sin(2 * np.pi * 2 * t / T + .8 * y)
    return x + salla(y), y, z + .5 * salla(y)

# ---- renk paletleri (dip, govde, uc, kenar)
PAL = np.array([[(1, .42, .06), (1, .05, .42), (.80, .10, 1), (1, .50, .85)],      # pembe
                [(.35, .10, 1), (.05, .35, 1), (.05, .95, 1), (.55, 1, 1)],        # buz mavisi
                [(1, .08, .30), (1, .34, .03), (1, .80, .12), (1, .92, .55)]])     # altin
def palet(i, u, kenar):
    a, b, c, d = PAL[i]; q = np.clip(u * 2, 0, 1)[:, None]; w = np.clip(u * 2 - 1, 0, 1)[:, None]
    r = a + (b - a) * q; r = r + (c - r) * w; r[kenar] = r[kenar] * .35 + d * .65; return r
PP = [palet(i, pu, pk_) for i in range(3)]
YES = np.array([.06, 1, .48]) + (np.array([.05, .75, 1]) - [.06, 1, .48]) * lu[:, None]; YES[lk_] = YES[lk_] * .5 + np.array([.55, 1, .9]) * .5
SAPR = np.tile([.10, 1., .55], (NS, 1)); ORG = np.tile([1., .80, .25], (NO, 1))

def renkler(t):
    c = PP[0].copy()
    for bas, i in ((DROP + BAR, 1), (DROP + 2 * BAR, 2), (DROP + 3 * BAR, 0)):          # her olcude renk dalgasi asagidan yukari
        m = np.clip((t - bas - .55 * pu) / .25, 0, 1)[:, None]; c = c + (PP[i] - c) * m
    return np.concatenate([SAPR, YES, c, ORG])

# ---- kamera
def anahtar(t, *kv): a = np.array(kv, float); i = max(0, min(np.searchsorted(a[:, 0], t, "right") - 1, len(a) - 2)); return a[i, 1] + (a[i + 1, 1] - a[i, 1]) * ease(t, a[i, 0], a[i + 1, 0])
def kamera(t):
    uz = anahtar(t, (0, 4.7), (.35, 4.6), (1.7, 7.0), (4.6, 6.3), (DROP - .15, 5.0), (DROP + 1.0, 6.7), (DROP + 3.4, 7.1), (12.3, 6.3), (T, 4.7))
    hy = anahtar(t, (0, 1.78), (1.7, 1.42), (4.6, 1.42), (DROP - .15, 1.78), (DROP + 1.0, 1.50), (12.3, 1.55), (T, 1.78))
    eg = np.radians(anahtar(t, (0, 17), (1.7, 9), (4.6, 8), (DROP - .15, 10), (DROP + 1.2, 13), (DROP + 3.4, 11), (T, 17)))
    return uz, hy, eg
F, CX, CY = 2300, 540, 660
def izdus(x, y, z, kam):
    uz, hy, eg = kam; yy = y - hy; c, s = np.cos(eg), np.sin(eg); d = np.maximum(uz + z * c - yy * s, .3); return CX + F * x / d, CY - F * (yy * c + z * s) / d, d

def serp(buf, X, Y, renk, g):
    ix, iy = np.floor(X).astype(int), np.floor(Y).astype(int); m = (ix >= 0) & (ix < W) & (iy >= 0) & (iy < H) & (g > .002); j = iy[m] * W + ix[m]
    for c in range(3): buf[..., c] += np.bincount(j, renk[m, c] * g[m], H * W).reshape(H, W)

# ---- tarla
def mini(n):
    k = R.integers(0, 6, n); u, v, g, kn = cizgiler(n, 4, .45, .2); x, y, z = petal(u, v, k, .55); s = R.random(n) < .16; w = R.random(n) < .2
    q = leaf(u, v, k % 2); x = np.where(w, q[0], x); y = np.where(w, q[1], y + 1.33); z = np.where(w, q[2], z)
    x = np.where(s, R.normal(0, .02, n), x); y = np.where(s, 1.35 * u, y); z = np.where(s, 0, z); return x + R.normal(0, .004, n), y, z, g, kn, u, s | w
TARLA = []
for zz in (2.6, 4.4, 6.6, 9.4, 13., 17.5):
    say = int(5 + zz * .75)
    for i in range(say):
        x0 = ((i + .5) / say - .5) * (6.2 + zz * 1.05) + R.normal(0, .18)
        if zz < 3 and abs(x0) < .95: x0 += .95 * (1 if x0 >= 0 else -1)
        TARLA.append((x0, zz + R.normal(0, .35), R.uniform(.62, .95), R.integers(0, 3), max(2200, int(15000 / (1 + zz * .22)))))
_t = []   # tek dizi
for x0, z0, bo, pi, n in TARLA:
    x, y, z, g, kn, u, yes = mini(n); r = palet(pi, u, kn); r[yes] = [.06, .8, .5]; a = R.random() * 6.28
    _t.append((x0 + bo * (x * np.cos(a) - z * np.sin(a)), bo * y, z0 + bo * (x * np.sin(a) + z * np.cos(a)), r, g * (2.1 - .055 * z0), np.full(n, np.hypot(x0, z0)), u))
TX, TY, TZ, TR, TG, TD, TU = (np.concatenate([q[i] for q in _t]) for i in range(7))

HA = R.random(46000) * 6.283; _h = R.random(46000); HR = np.where(_h < .7, 1.62, np.where(_h < .9, 1.74, 1.50)) + R.normal(0, .006, 46000); HG = np.where(_h < .7, .9, .35)
# ---- su piriltilari, yildiz, polen
NSU = 60000; sa, sr = R.random(NSU) * 6.283, 14 * R.random(NSU) ** .7; SX, SZ, SF = sr * np.cos(sa), sr * np.sin(sa), R.random(NSU)
YIL = R.random((620, 4)); NPO = 9000; PO = R.random((NPO, 6))
YY = np.arange(H, dtype=np.float32)[:, None]; XX = np.arange(W, dtype=np.float32)[None]

def bul(a, r, o):
    """o kat kucultup bulaniklastir."""
    k = max(1., float(a.max())); im = np.clip(a / k, 0, 1) ** .5; q = Image.fromarray((im * 255).astype(np.uint8))
    if o > 1: q = q.resize((W // o, H // o), Image.BOX)
    q = q.filter(ImageFilter.GaussianBlur(r / o))
    if o > 1: q = q.resize((W, H), Image.BICUBIC)
    return (np.asarray(q).astype(np.float32) / 255) ** 2 * k

def isik(t):
    kam = kamera(t); ust, yan = np.zeros((H, W, 3), np.float32), np.zeros((H, W, 3), np.float32)
    x, y, z = bicim(t); don = 2 * np.pi * t / T + .35 + .9 * np.sin(np.pi * np.clip((t - DROP) / (T - DROP), 0, 1)) ** 2
    c, s = np.cos(don), np.sin(don); x, z = x * c - z * s, x * s + z * c
    e = ease(t, .42 + .22 * RR, 1.25 + .3 * RR) * (1 - ease(t, GERI, GERI + 1.05)); x, y, z = shatter(x, y, z, e, t)
    X, Y, D = izdus(x, y, z, kam); renk = renkler(t)
    vurus = np.exp(-((t % BEAT) / BEAT) * 3.2) * (.32 if t > DROP and t < T - BAR * .5 else .10)
    sarj = ease(t, DROP - 1.3, DROP - .1) * (t < DROP); patla = np.exp(-max(0, t - DROP) * 2.6) * (t >= DROP)
    g = GG * neon(UU + .12 * (KK % 2), 16 * t / T) * (1 + vurus + 1.7 * patla) * (1 + .5 * e)
    g = g * np.where(PARCA == 0, 1 + 3.5 * sarj * np.sin(np.pi * (UU * 1.5 - t * 3)) ** 8, np.where(PARCA == 2, 1 - .55 * sarj * (1 - UU), 1))
    # ortme: ondeki yaprak arkadakini kapatir
    m = (PARCA == 2) & (e < .1); q = 6; w6 = W // q; ix, iy = (X / q).astype(int), (Y / q).astype(int); ic = (ix >= 0) & (ix < w6) & (iy >= 0) & (iy < H // q)
    zb = np.full(w6 * (H // q), 1e9); np.minimum.at(zb, iy[m & ic] * w6 + ix[m & ic], D[m & ic])
    ar = np.zeros(N); ar[ic] = np.clip((D[ic] - zb[iy[ic] * w6 + ix[ic]] - .10) / .10, 0, 1); g = g * (1 - .86 * ar * (1 - e))
    olc = (6. / D) ** 1.1; serp(ust, X + JX, Y + JY, renk, g * olc * .30)
    j = slice(None, None, 2); dal = lambda Y0, X0: X0 + (3 + .02 * np.abs(Y0 - 1200)) * np.sin(Y0 / 13 + 2 * np.pi * 9 * t / T) + JX[j][:len(X0)] * 9
    X2, Y2, _ = izdus(x[j], -y[j], z[j], kam); serp(yan, dal(Y2, X2), Y2 + JY[j] * 12, renk[j], (g * olc)[j] * .42)
    # tarla
    ac = ease(t, DROP + .05 + TD * .085, DROP + .45 + TD * .085) * (1 - ease(t, 12.0 + .05 * (18 - TD), 12.5 + .05 * (18 - TD)))
    if ac.max() > 0:
        yanma = 1 + 2.2 * np.exp(-np.maximum(0, t - DROP - .1 - TD * .085) * 4); g2 = TG * ac * yanma * (.75 + vurus + .8 * np.sin(np.pi * (TU * 2 - 16 * t / T)) ** 12)
        sx = TX + .03 * TY * np.sin(2 * np.pi * 3 * t / T + TZ); X, Y, D = izdus(sx, TY, TZ, kam); g2 = g2 * (7 / D) ** 1.2 * .75; ov = np.ones(len(X))
        ix, iy = (X / q).astype(int), (Y / q).astype(int); ic = (ix >= 0) & (ix < w6) & (iy >= 0) & (iy < H // q); ov[ic] = np.where(zb[iy[ic] * w6 + ix[ic]] < 1e8, .06, 1)
        serp(ust, X, Y, TR, g2 * ov); X2, Y2, _ = izdus(sx[j], -TY[j], TZ[j], kam); serp(yan, X2 + 4 * np.sin(Y2 / 9 + t * 5), Y2, TR[j], g2[j] * .9)
    # arkadaki neon halka: sarjda cizilir, nakaratta patlar
    ciz = ease(t, DROP - 1.6, DROP - .05); hg = (.35 * (t < DROP) + (t >= DROP) * (.75 + 2.2 * patla + vurus)) * (1 - ease(t, 12.2, T - .25))
    if ciz * hg > 0:
        X, Y, D = izdus(HR * np.cos(HA), 1.95 + HR * np.sin(HA), np.full(len(HA), 2.2), kam); a6 = (HA / 6.283 + .25) % 1; g4 = hg * (a6 < ciz) * HG * (.7 + .8 * np.sin(np.pi * (a6 * 3 - 8 * t / T)) ** 6)
        ix, iy = (X / q).astype(int), (Y / q).astype(int); ic = (ix >= 0) & (ix < w6) & (iy >= 0) & (iy < H // q); ov = np.ones(len(X)); ov[ic] = np.where(zb[iy[ic] * w6 + ix[ic]] < 1e8, .05, 1); ov[Y > izdus(0., 0., 2.2, kam)[1]] = 0
        hr = np.array([1, .12, .55]) + (np.array([.10, .65, 1]) - [1, .12, .55]) * (.5 - .5 * np.sin(HA))[:, None]; serp(ust, X, Y, hr, g4 * ov)
        X2, Y2, _ = izdus(HR * np.cos(HA), -1.95 - HR * np.sin(HA), np.full(len(HA), 2.2), kam); serp(yan, X2 + 5 * np.sin(Y2 / 11 + t * 4), Y2, hr, g4 * .8)
    # su: halkalar ve piriltilar
    ana = PAL[0][1] * .6 + .4 * np.array([.3, .5, 1]); h = np.zeros(NSU)
    for bas, hiz, guc in ((.45, 5.5, 1.4), (DROP, 7.5, 3.2), (DROP + .22, 7.5, 1.6), (DROP + BAR, 6.5, 1.2), (DROP + 2 * BAR, 6.5, 1.2)):
        yas = t - bas
        if 0 < yas < 2.6: h += guc * np.exp(-((sr - yas * hiz) / (.10 + .10 * yas)) ** 2) * (1 - yas / 2.6) ** 1.5
    h += .22 * np.exp(-sr * .5) * (np.sin(SF * 40 + 2 * np.pi * np.round(3 + SF * 6) * t / T) > .6)
    X, Y, D = izdus(SX, 0 * SX, SZ, kam); serp(ust, X, Y, np.tile(ana, (NSU, 1)), h * (6 / D) * 1.5)
    # polen: acilista fiskirir, sonra suzulur
    pa = PO[:, 0] * 6.283
    if DROP < t < T - .2:
        u = np.maximum(t - DROP - .5 * PO[:, 5] ** 2 - 2.4 * (PO[:, 5] > .6) * PO[:, 4], 0); hz = .25 + 1.15 * PO[:, 1]; r = hz * (1 - np.exp(-1.5 * u)) * (1 + .15 * u)
        py = 1.9 + (1.1 + 1.9 * PO[:, 2]) * (1 - np.exp(-1.7 * u)) - .16 * u * u; g3 = (u > 0) * np.exp(-u * .75) * (.4 + .6 * np.sin(u * 9 + PO[:, 3] * 6) ** 2) * 1.9 * (1 - ease(t, 12.2, T - .3))
        X, Y, D = izdus(r * np.cos(pa + u * .7), py, r * np.sin(pa + u * .7), kam); serp(ust, X, Y, np.where(PO[:, 3:4] < .6, [[1., .72, .25]], [[1., .35, .8]]), g3 * (6 / D) * 1.2)
    return ust, yan, kam, patla

FONT = ImageFont.truetype("/usr/share/fonts/truetype/jetbrains-mono/JetBrainsMono-Regular.ttf", 28)
KOD = open(__file__, encoding="utf-8").read().split("# --- on screen ---\n", 1)[1].split("\n# --- end ---", 1)[0].rstrip().split("\n")
TOP = np.cumsum([0] + [len(s) + 6 for s in KOD])
BOYA = re.compile(r'(?P<y>""".*?"""|#.*)|(?P<k>\b(?:def|return|if|else)\b)|(?P<s>(?<!\w)\.?\d+\.?\d*)|(?P<f>\b\w+(?=\())|(?P<o>[^\s\w]+)|(?P<w>\w+)')
RENK = {"y": (150, 158, 200), "k": (255, 90, 180), "s": (255, 200, 110), "f": (90, 225, 255), "o": (170, 165, 205), "w": (236, 234, 250)}

def yazi(t):
    im = Image.new("RGB", (W, H)); d = ImageDraw.Draw(im); n = TOP[-1] * np.clip((t + .9) / (T - .9), 0, 1); on = min(len(KOD) - 1, np.searchsorted(TOP, n, "right") - 1)
    kay = max(0, on - 7 + np.clip((n - TOP[on]) / (TOP[on + 1] - TOP[on]) * 2.5, 0, 1) - 1); cw = FONT.getlength("m"); f0 = ease(t, 0, .25) * (1 - ease(t, T - .55, T - .1))
    for i in range(int(kay), on + 1):
        yy = 1330 + (i - kay) * 42; f = f0 * np.clip(1 - (kay - i) * 1.4, 0, 1) * (1 if i == on else .80); s = KOD[i][:max(0, int(n - TOP[i]))]
        ton = lambda c: tuple(int(v * f) for v in c); d.text((60, yy), f"{i + 1:2d}", font=FONT, fill=ton((95, 85, 140)))
        for m in BOYA.finditer(s): d.text((60 + (3.2 + m.start()) * cw, yy), m.group(), font=FONT, fill=ton(RENK[m.lastgroup]))
        if i == on: xx = 60 + (3.2 + len(s)) * cw; d.rectangle((xx + 2, yy + 4, xx + 16, yy + 34), fill=ton((255, 90, 180)))
    return np.asarray(im).astype(np.float32) / 255

def kare(i):
    t = i / KARE * T; ust, yan, kam, patla = isik(t); a = np.zeros((H, W, 3), np.float32); uz, hy, eg = kam
    ufuk = CY - F * np.tan(eg) if eg < .5 else 0
    # gok ve su zemini
    q = np.exp(-np.abs(YY - ufuk) / np.where(YY < ufuk, 170, 330)); a += (np.array([.006, .004, .020]) + q[..., None] * (np.array([.055, .012, .085]) * (1 + 1.5 * patla)))
    for x, y, f, b in YIL:
        yy = int(ufuk - 8 - y * 900); xx = int(x * W)
        if 0 <= yy < H: a[yy:yy + 1 + (b > .93), xx:xx + 1 + (b > .93)] += (.15 + .9 * b ** 3) * (.6 + .4 * np.sin(2 * np.pi * (round(2 + 6 * f) * t / T + f)))
    guc = np.clip(1 - (YY - 1230) / 620, .10, 1)[..., None] * .42; ref = np.stack([bul(yan[..., c], 5, 2) for c in range(3)], -1); L = ust + (yan * .25 + ref * 1.0) * guc
    for c in range(3): k = L[..., c]; a[..., c] += .95 * k + .60 * bul(k, 1.6, 1) + .62 * bul(k, 11, 4) + .85 * bul(k, 46, 8)
    a = 1 - np.exp(-1.7 * a); a = a + .16 * patla * np.exp(-((XX - CX) ** 2 + (YY - 620) ** 2) / 420 ** 2)[..., None] * np.array([1, .55, .9])
    kod = yazi(t); pan = np.clip((YY - 1270) / 70, 0, 1) * np.clip((1740 - YY) / 90, 0, 1); a = a * (1 - .62 * pan[..., None]); a = np.where(kod.max(2, keepdims=True) > 0, np.maximum(a * .4, kod), a)
    v = 1 - .28 * (((XX - 540) / 800) ** 2 + ((YY - 860) / 1300) ** 2); a = a * v[..., None] + np.random.default_rng(i).normal(0, .006, (H, W, 1))
    return (np.clip(a, 0, 1) * 255).astype(np.uint8).tobytes()

if __name__ == "__main__":
    cikti = sys.argv[1]
    if cikti.endswith(".png"): Image.frombytes("RGB", (W, H), kare(int(float(sys.argv[2]) / T * KARE))).save(cikti); sys.exit()
    import neon_tulip_muzik; neon_tulip_muzik.muzik(cikti + ".wav", T, BEAT)
    ses = cikti[:-4] + "-silent.mp4"
    ff = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-crf", "18", "-preset", "veryfast",
        "-maxrate", "22M", "-bufsize", "40M", "-pix_fmt", "yuv420p", "-movflags", "+faststart", ses], stdin=subprocess.PIPE)
    with Pool(4) as p:
        for b in p.imap(kare, range(KARE), chunksize=4): ff.stdin.write(b)
    ff.stdin.close()
    if ff.wait(): sys.exit(1)
    sys.exit(subprocess.call(["ffmpeg", "-y", "-v", "error", "-i", ses, "-i", cikti + ".wav", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-af", "loudnorm=I=-14:TP=-1.5", "-ar", "44100", "-t", f"{KARE / FPS}", "-movflags", "+faststart", cikti]))
