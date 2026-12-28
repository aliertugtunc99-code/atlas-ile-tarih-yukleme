"""One Drop: tek_damla.py'nin hizli (14.4 sn), Ingilizce kodlu surumu.
python3 one_drop.py cikti.mp4  (yaninda -silent.mp4 de uretir)  |  python3 one_drop.py kare.png 6.0 (video saniyesi)"""
import subprocess, sys, wave
from multiprocessing import Pool
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

W, H, FPS, SURE, N = 1080, 1920, 30, 14.4, 270000
MX, MY = 540, 700
R = np.random.default_rng(1500)
U, V, S = R.random(N), R.random(N), R.normal(size=N)      # her tanenin kaderi
yum = lambda x: (lambda q: q * q * (3 - 2 * q))(np.clip(x, 0, 1))
ease = lambda t, a, b: yum((t - a) / (b - a))

_b = [(0., 0., 150., 1)] + [(R.normal(0, 210), R.normal(0, 250), R.uniform(75, 150), i % 2) for i in range(30)]
DROPS = [(x, y, r, m, .7 if i == 0 else 1.5 + i * .075) for i, (x, y, r, m) in enumerate(_b)]
_p = np.array([r * r * m for _, _, r, m, _ in DROPS]); OWNER = np.sort(R.choice(len(DROPS), N, p=_p / _p.sum()))

# --- ekranda akan bolum basi ---
def marble(t):
    """Each drop pushes the older ones aside."""
    x, y = np.zeros(N), np.zeros(N)
    for i, (cx, cy, r, ink, born) in enumerate(DROPS):
        r = r * ease(t, born, born + 1.1) + 1e-3
        dx, dy = x - cx, y - cy
        push = np.sqrt(1 + r * r / (dx**2 + dy**2 + 1))
        old = OWNER < i
        x = np.where(old, cx + dx * push, x)
        y = np.where(old, cy + dy * push, y)
        new = OWNER == i
        a, q = 2 * np.pi * U[new], r * np.sqrt(V[new])
        x[new] = cx + q * np.cos(a)
        y[new] = cy + q * np.sin(a)
    comb = 95 * ease(t, 3.6, 5.4)  # comb the ink
    y = y + comb * np.sin(x / 62)
    x = x + comb * .8 * np.sin(y / 88)
    return x, y

def tulip():
    """A flower opens on the water."""
    k = (U * 5).astype(int) - 2  # five petals
    u = V ** .8
    v = np.sin(np.pi * (R.random(N) - .5))  # denser at edges
    wide = 92 * np.sin(np.pi * u ** .62) ** .9
    x = k * (34 * np.sin(np.pi * u ** .7) + 62 * u ** 3)
    x = x + v * wide * (1 - .12 * abs(k))
    y = 60 - (400 - 26 * abs(k)) * u
    stem = R.random(N) < .20  # stem, two leaves
    s, c = V, R.integers(-1, 2, N)
    thick = 4 + 20 * abs(c) * np.sin(3.1 * s)
    ex = c * 150 * s ** 1.6 + S * thick
    ey = 450 - (390 - 130 * abs(c)) * s
    return np.where(stem, ex, x), np.where(stem, ey, y)

def eye():
    """The tulip closes. Someone looks at you."""
    a, q = 2 * np.pi * U, V
    fiber = .07 * np.sin(a * 47) + .05 * np.sin(a * 113)
    r = 64 + 112 * (q ** .8 + fiber * q)  # iris fibers
    kind = R.random(N)
    r = np.where(kind < .22, 174 + 3 * S, r)  # rim
    r = np.where(kind < .12, 60 * np.sqrt(q), r)  # pupil
    x, y = r * np.cos(a), r * np.sin(a)
    kx = 760 * (U - .5)
    upper = -178 * (1 - (kx / 382) ** 2) ** .8  # eyelids
    lower = 128 * (1 - (kx / 382) ** 2) ** .9
    lid = np.clip(1 - (x / 382) ** 2, 0, 1)  # lid cover
    spill = (y < -170 * lid ** .8) | (y > 122 * lid ** .9)
    y = np.where(spill, y * R.uniform(-.95, .95, N), y)
    size = 74 * V * (.5 + abs(kx) / 420)  # lashes
    idx = np.round(U * 74)
    lash = idx / 74 * 740 - 370 + 5 * np.sin(idx * 12.9)
    size = size * (.8 + .3 * np.sin(idx * 78.2))
    root = -178 * (1 - (lash / 382) ** 2) ** .8
    for lo, hi, X, Y in (
        (.50, .62, kx, upper + 3 * S),
        (.62, .67, kx, lower + 2 * S),
        (.67, .75, lash + lash * size**1.5 / 3300, root - size),
        (.75, .81, kx * 1.06, upper - 46 + 5 * S),
        (.81, .90, kx * 1.1, upper - 170 + 15 * S + kx * .06)):
        m = (kind > lo) & (kind <= hi)
        x, y = np.where(m, X, x), np.where(m, Y, y)
    return x, y

def dome():
    """Inside the pupil, another sky."""
    q, w = V, R.random(N) - .5
    inner, outer = ring(16, 28, 120), ring(40, 170, 408)
    kind = R.random(N)
    r = np.where(kind < .16, inner, outer)
    slices = np.where(kind < .16, 16, 40)
    bend = curl(q, kind) * sign(w)
    a = (np.floor(U * slices) + .5 + bend) / slices
    for lo, hi, rr in ((.60, .66, 138), (.66, .72, 156),
                       (.72, .78, 420), (.78, .82, 512)):
        r = np.where((kind > lo) & (kind <= hi), rr + 2 * S, r)
    window = kind > .82  # forty windows of light
    arch = .30 * np.sqrt(np.clip(1 - q ** 3, 0, 1))
    pane = (np.floor(U * 40) + .5 + 2 * w * arch) / 40
    a = np.where(window, pane, a)
    r = np.where(window, 434 + 64 * q, r)
    return r, 2 * np.pi * a, window

def galaxy(t):
    """The drop grew into a universe."""
    arm = np.floor(U * 3)  # three spiral arms
    r = 14 + 520 * V ** 1.5
    a = arm * 2.094 + 2.5 * np.log(r / 14)
    a = a + S * (.16 + 26 / r) + (t - 18) * 60 / (r + 90)
    tilt = 1.12 * ease(t, 19, 22.5)  # camera tilts
    z = R.normal(0, 1, N) * (6 + 46 * np.exp(-r / 60))
    x, y = r * np.cos(a), r * np.sin(a)
    y = y * np.cos(tilt) + z * np.sin(tilt)
    far = 1 - .80 * ease(t, 20.5, 24)  # and we drift away
    return x * far, y * far
# --- ekranda akan bolum sonu ---

sign = lambda w: np.where(w > 0, 1, -1)
ring = lambda n, a, b: a + (b - a) * V
def curl(q, tur):
    """Kemerli dilim deseni: ic ice uc sivri yaprak."""
    k = np.floor(tur * 997 % 3) / 3; return (.46 - .40 * k) * np.sin(np.pi * np.clip(q * (1 + .25 * k), 0, 1) ** .75)

def tohumlu(f, s, *a):
    global R; R = np.random.default_rng(s); return f(*a)
def sirala(x, y):
    """Acisi yakin taneler komsu kalsin: gecisler iplik iplik akar."""
    return np.lexsort((np.hypot(x, y), np.round(np.arctan2(y, x) * 90)))
LX, LY = tohumlu(tulip, 1); LX, LY = LX * 1.28, LY * 1.28 - 20; GX, GY = tohumlu(eye, 2); KR, KA, KP = tohumlu(dome, 3)
EX, EY = marble(5.8); o_e = sirala(EX, EY)
def esle(x, y, o):
    s = sirala(x, y); i = np.empty(N, int); i[o] = s; return i
i_l = esle(LX, LY - 60, o_e); LX, LY = LX[i_l], LY[i_l]
i_g = esle(GX, GY, sirala(LX, LY - 60)); GX, GY = GX[i_g], GY[i_g]
gx0, gy0 = tohumlu(galaxy, 4, 18.); ko = np.lexsort((KR, np.round(KA * 90))); go = np.lexsort((np.hypot(gx0, gy0), np.round((np.arctan2(gy0, gx0) % (2 * np.pi)) * 90)))
i_k = np.empty(N, int); i_k[go] = ko; KR, KA, KP = KR[i_k], KA[i_k], KP[i_k]
AF = R.random(N) * 6.28; GEC = R.random(N) * .35

def akis(x, y, t):
    """Girdapli savrulma."""
    a = np.sin(x / 130 + t * .7) + np.cos(y / 110 - t * .5); b = np.cos(x / 95 - t * .6) + np.sin(y / 140 + t * .4)
    c = np.sin((x + y) / 60 + t); return a + .4 * c, b - .4 * c
def donus(A, B, t, a, b, guc):
    e = yum((t - a) / (b - a) * 1.35 - GEC); s = np.sin(np.pi * e) * guc
    x, y = A[0] + (B[0] - A[0]) * e, A[1] + (B[1] - A[1]) * e; dx, dy = akis(x, y, t)
    return x + dx * s + S * s * .10, y + dy * s + np.cos(AF) * s * .10

HARITA = np.array([(0, .4), (.3, .75), (2.7, 5.6), (3.6, 7.7), (4.8, 9.3), (5.7, 11.1), (6.5, 12.2), (7.2, 13.5), (8.1, 15.4), (9.8, 17.7), (10.8, 19.5), (12.2, 21.5), (14.4, 23.15)])
_vt = np.arange(-1, SURE + 1, .01); _st = np.interp(_vt, *HARITA.T); _p = np.hanning(33); _st[100:-100] = np.convolve(_st, _p / _p.sum(), "same")[100:-100]
hikaye = lambda v: float(np.interp(v, _vt, _st))          # sekillerde yavas, gecislerde hizli

YILDIZ = np.random.default_rng(8).random((900, 3))
FONT = ImageFont.truetype("/usr/share/fonts/truetype/jetbrains-mono/JetBrainsMono-Regular.ttf", 24)
KOD = open(__file__, encoding="utf-8").read().split("bolum basi ---\n", 1)[1].split("# --- ekranda akan bolum sonu", 1)[0].rstrip().split("\n")
_b = [i for i, s in enumerate(KOD) if s.startswith("def ")]
CAPA_T, CAPA_L = [0, 5.8, 9.2, 13.4, 18.2, 23.4], [0, _b[1], _b[2], _b[3], _b[4], len(KOD) - 1]

def basla(x, y, w=None):
    ix, iy = (x + MX).astype(int), (y + MY).astype(int); m = (ix >= 0) & (ix < W) & (iy >= 0) & (iy < H)
    return np.bincount(iy[m] * W + ix[m], None if w is None else np.broadcast_to(w, x.shape)[m], H * W).reshape(H, W).astype(np.float32)
def bul(a, r, k=1.):
    """k: 8 bite sikistirma olcegi. Buyuk yaricap kucuk resimde."""
    im = Image.fromarray((np.clip(a / k, 0, 1) * 255).astype(np.uint8))
    if r > 5: return np.asarray(im.resize((W // 4, H // 4), Image.BOX).filter(ImageFilter.GaussianBlur(r / 4)).resize((W, H), Image.BILINEAR)).astype(np.float32) / 255 * k
    return np.asarray(im.filter(ImageFilter.GaussianBlur(r))).astype(np.float32) / 255 * k
YY, XX = np.mgrid[0:H, 0:W].astype(np.float32); MES = np.hypot(XX - MX, YY - MY)
KAGIT = .955 + .022 * bul(np.random.default_rng(3).random((H, W)), 1.4) - .10 * np.clip((MES - 500) / 1300, 0, 1) ** 2

def kare(i):
    t = hikaye(i / FPS); murek = isik = None; bebek = 0.
    if t < 14.4:                                                                             # murekkep, beyaz kagit
        if t < 5.8:
            x, y = marble(t); gir = np.array([ease(t, d[4] - .05, d[4] + .25) for d in DROPS])[OWNER]; w = np.where(OWNER == 0, 1, gir)
            if t < .75: d = t / .7; q = 15 * np.sqrt(V); x = q * np.cos(6.283 * U) * (1 - .25 * d); y = q * np.sin(6.283 * U) * (1 + .7 * d) - 660 * (1 - d * d); w = np.full(N, .035)
            elif t < 1.9: w = np.where(OWNER == 0, w * (.06 + .94 * ease(t, .75, 1.8)), w)
        else:
            w = np.ones(N)
            if t < 8.: x, y = donus((EX, EY), (LX, LY), t, 5.8, 7.9, 95)
            elif t < 9.3: x, y = LX + 5 * np.sin(LY / 90 + t * 2), LY + 3 * np.sin(LX / 60 + t * 1.6)
            else: x, y = donus((LX + 5 * np.sin(LY / 90 + 18.6), LY + 3 * np.sin(LX / 60 + 14.88)), (GX, GY), t, 9.3, 11.2, 110)
            z = np.exp(3.2 * ease(t, 12.2, 14.4) ** 1.25); x, y = x * z, y * z; bebek = 60 * z * ease(t, 10.9, 11.4) if t < 12.2 else 60 * z
            w = w / z ** .55 * (1 - .5 * ease(t, 6.6, 7.8) * (1 - ease(t, 9.6, 11)))
        d = basla(x, y, w); D = .55 * d + 1.05 * bul(d, 1.1, 6.) + .35 * bul(d, 12, 3.)
        if .7 < t < 3.2:                                                                     # sudaki halkalar
            for k in range(4):
                r = (t - .7 - k * .16) * 330
                if r > 0: D += .20 * np.exp(-((MES - r) / (3 + r * .012)) ** 2) * max(0, 1 - (t - .7) / 2.4)
        murek = KAGIT[..., None] * np.exp(-D[..., None] * np.array([1., .97, .90], np.float32))
    if t > 12.6:                                                                             # isik, karanlik
        a = np.full((H, W, 3), 0., np.float32) + np.array([.012, .012, .020], np.float32)
        gor = ease(t, 13., 15.2); altin = np.array([1., .74, .34]); beyaz = np.array([.86, .90, 1.])
        kx, ky = (lambda rr, aa: (rr * np.cos(aa), rr * np.sin(aa)))(KR * (.12 + .88 * ease(t, 12.8, 15.4)) * (1 + .05 * ease(t, 15.4, 18)), KA + .16 * (t - 15) * np.where(KR < 165, -1, 1))
        if t < 17.8: x, y = kx, ky; ge = 0.
        else:
            g = tohumlu(galaxy, 4, t); x, y = donus((kx, ky), g, t, 17.8, 19.8, 70); ge = ease(t, 17.8, 19.8)
        sic = np.clip(np.where(KP, .95, .22) * (1 - ge) + ge * np.exp(-np.hypot(x, y) / (70 + 170 * (1 - .8 * ease(t, 20.5, 24)))) * 1.25, 0, 1) * ease(t, 14.6, 16.2)
        kir = np.where(KP, 1.25 + .5 * np.sin(t * 3 + np.floor(KA * 6.37) * 1.7), .85) * (1 - ge) + ge
        for c in range(3):
            L = basla(x, y, (beyaz[c] * (1 - sic) + altin[c] * sic) * kir * gor); a[..., c] += .34 * L + .42 * bul(L, 1.2, 5.) + .55 * bul(L, 16, 2.)
        yp = ease(t, 18.2, 21)
        if yp > 0:
            sy, sx, sb = YILDIZ.T; p = sb ** 4 * yp * (.6 + .4 * np.sin(t * 2.5 + sb * 60)); q = np.zeros((H, W), np.float32); q[(sy * H).astype(int), (sx * W).astype(int)] = p; a += (q + 2.5 * bul(q, 1.3))[..., None] * .9
        isik = 1 - np.exp(-1.25 * a); isik *= 1 - .92 * ease(t, 23.3, 24)
    if murek is None: im = isik
    else:
        m = np.clip((bebek - MES) / (2 + bebek * .03) + .5, 0, 1)[..., None] if bebek > 0 else 0.
        im = murek * (1 - m) + (isik if isik is not None else np.array([.012, .012, .020])) * m
        if bebek > 0 and t < 13.4: im = im + (np.exp(-(((XX - MX + 22 * bebek / 60) ** 2 + (YY - MY + 24 * bebek / 60) ** 2) / (11 * bebek / 60) ** 2)) * .85 * ease(t, 11, 11.5) * (1 - ease(t, 12.4, 13.3)))[..., None]   # gozdeki pirilti
    im = Image.fromarray((np.clip(im, 0, 1) * 255).astype(np.uint8)); koyu = t > 13.55
    # kod: sahneyle es zamanli akar
    ust = Image.new("L", (W, H)); dr = ImageDraw.Draw(ust); s = np.interp(t, CAPA_T, CAPA_L); on = int(s); y0 = 1540
    for j in range(on - 9, on + 6):
        if 0 <= j < len(KOD):
            y = y0 + (j - s) * 36; f = np.clip(1 - abs(y - y0 + 40) / 250, 0, 1) ** .7 * ease(t, .0, .6) * (1 - ease(t, 23.2, 23.9))
            dr.text((70, y), f"{j + 1:3d}", font=FONT, fill=int(110 * f)); dr.text((140, y), KOD[j], font=FONT, fill=int((255 if j == on else 215) * f))
    im.paste((226, 224, 218) if koyu else (22, 22, 26), (0, 0), ust); return im.tobytes()

def muzik(yol):
    """Ozgun beste: Re hicaz, 100 bpm. Bendir, tel, ney benzeri nefesli, pad. Disaridan ses yok."""
    sr, B = 44100, .6; n = int(sr * SURE); T = np.arange(n) / sr; r = np.random.default_rng(6); L, Rr, K = np.zeros(n), np.zeros(n), np.zeros(n)
    hz = lambda m: 440 * 2 ** ((m - 69) / 12); F2 = 1 << 20
    zarf = lambda a, b, c, d: np.clip((T - a) / b, 0, 1) * np.clip((c + d - T) / d, 0, 1)
    def bant(s, a, b): q = np.fft.rfft(s); f = np.fft.rfftfreq(len(s), 1 / sr); return np.fft.irfft(q * np.exp(-((np.log(f + 1) - np.log((a * b) ** .5)) / np.log(b / a) * 1.6) ** 2), len(s))
    def koy(bas, s, g, pan=.5):
        i = int(bas * sr); s = s[:max(0, n - i)] * g; L[i:i + len(s)] += s * (1 - pan) * 2; Rr[i:i + len(s)] += s * pan * 2
    AKOR = [(0, 6, (38, 50, 57, 62)), (6, 10, (39, 51, 58, 63)), (10, 12, (43, 50, 58, 62)), (12, 16, (38, 50, 57, 62, 66)), (16, 18, (39, 55, 58, 63, 67)), (18, 24, (38, 50, 57, 62, 66, 69))]
    for a, c, us in AKOR:
        z = zarf(max(0, a * B - .15), .35, c * B, .5)
        for m in us:
            for d, s in ((-.07, .8), (0., .5), (.07, .2)):
                q = sum(np.sin(2 * np.pi * hz(m + d) * h * T + m * h + 6 * d) / h ** 2.3 for h in range(1, 6)) * z * .024; L += q * s; Rr += q * (1 - s)
    x = np.arange(int(.9 * sr)) / sr                                                        # tel: sekizlik arpej
    for e in range(1, 46):
        us = next(u for a, c, u in AKOR if a <= e / 2 < c); m = us[1:][(e * 2 + e // 4) % len(us[1:])] + 12; f = hz(m)
        koy(e * B / 2, sum(np.sin(2 * np.pi * f * h * x) * np.exp(-x * (5 + 3 * h)) / h for h in range(1, 7)) * np.clip(x / .002, 0, 1), .06 if e < 24 else .085, .3 + .4 * (e % 2))
    x = np.arange(int(.5 * sr)) / sr; gur = bant(r.standard_normal(len(x)), 1500, 6000); gur /= gur.std()     # bendir
    dum = np.sin(2 * np.pi * (72 * x + 1.6 * (1 - np.exp(-x * 35)))) * np.exp(-x * 9); tek = (.16 * gur + .5 * np.sin(2 * np.pi * 330 * x)) * np.exp(-x * 34)
    for v in range(4, 23):
        if v in (11,): continue                                                             # gecisten once nefes
        if v % 2 == 0: koy(v * B, dum, .42)
        else: koy(v * B, tek, .22, .6)
        koy((v + .5) * B, tek, .10, .35)
        if v % 4 == 2: koy((v + .75) * B, dum, .24)
    nef = bant(r.standard_normal(n), 900, 2600); nef /= nef.std()
    for a, d, m, m0 in ((2, 1.5, 74, 73), (3.5, .5, 75, 74), (4, 1.5, 78, 75), (6, 1.5, 79, 78), (7.5, .5, 78, 79), (8, 1.5, 75, 78), (9.5, 1.8, 74, 75), (13, 1.5, 81, 79), (14.5, .5, 82, 81), (15, 1.5, 81, 82), (17, 1, 79, 81), (18, 1.5, 78, 79), (19.5, .5, 75, 78), (20, 3.4, 74, 75)):
        a, d = a * B, d * B; u = T - a; f = hz(m0 + (m - m0) * np.clip(u / .08, 0, 1) + .16 * np.sin(2 * np.pi * 5 * T) * np.clip((u - .3) / .5, 0, 1)); fz = 2 * np.pi * np.cumsum(f) / sr
        q = (np.sin(fz) + .42 * np.sin(2 * fz) + .20 * np.sin(3 * fz) + .07 * nef) * zarf(a, .07, a + d - .06, .14) * .095; L += q; Rr += q * .85
    u = np.maximum(T - .27, 0); K += np.sin(2 * np.pi * (520 * u + 900 * u * u * (u < .09) + (u >= .09) * 162 * (u - .045))) * np.exp(-u * 17) * (T > .27) * .55     # damla
    for a in np.arange(.7, 1.9, .1): u = np.maximum(T - a, 0); f = r.uniform(600, 1500); K += np.sin(2 * np.pi * (f * u + 1800 * u * u)) * np.exp(-u * 32) * (T > a) * .08
    for a, g in ((.27, .35), (12 * B, 1.), (18 * B, .6)): u = np.maximum(T - a, 0); K += np.sin(2 * np.pi * (40 * u + 5 * (1 - np.exp(-u * 9)))) * np.exp(-u * 2.2) * (T > a) * g * .6
    K += bant(r.standard_normal(n) * np.clip((T - 6.2) / 1., 0, 1) ** 2.5 * (T < 7.2), 300, 4000) * .30
    ns = int(2.6 * sr)
    def yanki(s): ir = np.convolve(r.standard_normal(ns), np.ones(9) / 9, "same") * np.exp(-np.arange(ns) / sr * 2.4); ir /= np.sqrt((ir ** 2).sum()); return s + .45 * np.fft.irfft(np.fft.rfft(s, F2) * np.fft.rfft(ir, F2), F2)[:n]
    A = np.stack([yanki(L + K), yanki(Rr + K)], 1); A = np.tanh(A * 1.3) * np.clip((SURE - T) / .5, 0, 1)[:, None]; A = A / np.abs(A).max() * .85
    with wave.open(yol, "wb") as w: w.setnchannels(2); w.setsampwidth(2); w.setframerate(sr); w.writeframes((A * 32767).astype("<i2").tobytes())

if __name__ == "__main__":
    cikti = sys.argv[1]
    if cikti.endswith(".png"): Image.frombytes("RGB", (W, H), kare(int(float(sys.argv[2]) * FPS))).save(cikti); sys.exit()
    muzik(cikti + ".wav")
    ff = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-i", cikti + ".wav", "-c:v", "libx264", "-crf", "20", "-preset", "veryfast",
        "-maxrate", "16M", "-bufsize", "28M", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-af", "loudnorm=I=-15:TP=-1.5", "-ar", "44100", "-t", str(SURE), "-movflags", "+faststart", cikti], stdin=subprocess.PIPE)
    with Pool(4) as p:
        for b in p.imap(kare, range(int(FPS * SURE)), chunksize=6): ff.stdin.write(b)
    ff.stdin.close()
    if ff.wait(): sys.exit(1)
    sys.exit(subprocess.call(["ffmpeg", "-y", "-v", "error", "-i", cikti, "-an", "-c:v", "copy", "-movflags", "+faststart", cikti[:-4] + "-silent.mp4"]))
