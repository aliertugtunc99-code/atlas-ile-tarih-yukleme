"""Gece Plagi: donen plagin ustunde ASCII Istanbul, 20 sn dikey video.
Kullanim: python3 gece_plagi.py cikti.mp4   |   python3 gece_plagi.py kare.png 9.5"""
import subprocess, sys, wave
from multiprocessing import Pool
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from lale import panel

FPS, SURE = 30, 20.0
GW, GH, HX, HY = 216, 156, 5, 8          # 216x156 karakterlik ekran
RNG = np.random.default_rng(1453)
ALTIN, PEMBE, CAM = (1., .72, .32), (1., .25, .68), (.25, .9, 1.)
BAKIR = (.55, .26, .20)
SEHIR = []                                # (nokta, normal, renk, isik, faz)

def yumusak(t, a, b):
    x = np.clip((t - a) / (b - a), 0, 1)
    return x * x * (3 - 2 * x)

def ekle(p, n, renk, isik=0., faz=None):
    p = np.asarray(p, float).reshape(-1, 3); m = len(p)
    if faz is None: faz = np.arctan2(p[:, 2].mean(), p[:, 0].mean()) % (2 * np.pi) / (2 * np.pi)
    SEHIR.append((p, np.broadcast_to(n, (m, 3)), np.broadcast_to(renk, (m, 3)), np.broadcast_to(isik, m), np.full(m, faz)))

# --- ekranda akan bolum basi ---
def donel(x, z, y, r, renk, isik=0., faz=None):
    """Bir profil dondur: kule de olur, kubbe de."""
    a = np.arange(0, 6.28, .045 / max(r.max(), .1))
    a, i = np.meshgrid(a, np.arange(len(y)))
    n = np.stack([np.cos(a), 0 * a + .35, np.sin(a)], -1)
    p = n * r[i][..., None] + [x, 0, z]
    p[..., 1] = y[i]
    ekle(p, n.reshape(-1, 3), renk, isik, faz)

def kule(x, z, h, r, renk, kulah, faz=None):
    """Govde, serefe, sivri kulah."""
    y = np.arange(0, h, .06)
    k = np.where(np.abs(y / h - .8) < .035, 1.28, 1.) * r
    donel(x, z, y, k, renk, .12, faz)
    for kat in (.35, .62, .92):    # isikli katlar
        yy = h * kat + np.arange(0, .16, .05)
        donel(x, z, yy, 0 * yy + r * 1.03, CAM, .7, faz)
    y = np.arange(0, 1, .03)
    k = 1.12 * r * (1 - y)
    donel(x, z, h + y * kulah, k, PEMBE, .3, faz)

def cami(x, z):
    """Kubbe goge, minareler aya."""
    kutu(x, z, 3.0, 3.0, 1.3, BAKIR)
    a = np.linspace(0, np.pi / 2, 40)
    y, r = 1.3 + 1.5 * np.sin(a), 1.4 * np.cos(a)
    donel(x, z, y, r, ALTIN, .1)
    for i in (-1, 1):
        for j in (-1, 1):
            y, r = 1.2 + .6 * np.sin(a), .6 * np.cos(a)
            donel(x + i, z + j, y, r, ALTIN)
            mx, mz = x + 1.9 * i, z + 1.9 * j
            kule(mx, mz, 3.7, .13, ALTIN, .9)

def kopru(x):
    """Iki yaka arasinda bir gerdanlik."""
    z = np.arange(-4.4, 4.4, .03)
    s = np.abs(np.abs(z) - 2.6)
    kablo = 1.3 + .33 * z * z
    orta = np.abs(z) < 2.6
    kablo = np.where(orta, kablo, 3.5 - 1.2 * s)
    for dx in (-.25, .25):
        xx, yol = 0 * z + x + dx, 0 * z + 1.1
        ekle(np.c_[xx, kablo, z], UST, PEMBE, .9, .5)
        ekle(np.c_[xx, yol, z], UST, CAM, .9, .5)
        for k in (-2.6, 2.6):
            kutu(x + dx, k, .16, .16, 3.5, CAM, .5)

def istanbul():
    """Butun sehir tek plaga sigar."""
    kule(0, 0, 5.0, .85, ALTIN, 1.7, 0.)  # Galata
    cami(5.7, 0)                          # yedi tepe
    kopru(-4.3)                           # Bogaz
    kule(-7.2, 0, 1.2, .38, ALTIN, .6, .5) # Kiz Kulesi
    for x, z, h, renk in mahalle(190):
        kutu(x, z, .85, .85, h, renk)

def yuksel(t, faz):
    """Igne degince sehir uyanir, sarki bitince uyur."""
    x = np.clip((t - 1.2 - 5.5 * faz) / 1.5, 0, 1)
    cik = 1 - (1 - x) ** 3 * np.cos(x * 7)
    return cik * (1 - yumusak(t, 17.2 + faz, 18.6 + faz))

def kamera(p):
    """Biraz yukaridan, biraz uzaktan."""
    y, z = p[:, 1], p[:, 2]
    yuk = y * np.cos(.62) + z * np.sin(.62)
    der = 27 + z * np.cos(.62) - y * np.sin(.62)
    k = 1290 / der
    return 540 + k * p[:, 0], 800 - k * yuk, der

def plak(t):
    """Yirmi saniyede tek tur. Acelemiz yok."""
    a = 2 * np.pi * t / 20
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
# --- ekranda akan bolum sonu ---

UST = (0., 1., 0.)
def kutu(x, z, w, d, h, renk, faz=None, donus=0., y0=0., camli=True):
    ad = .065; renk = np.array(renk); tohum = RNG.integers(1 << 30); pr = np.random.default_rng(tohum).random((64, 32))
    c, s = np.cos(donus), np.sin(donus); R = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    if faz is None: faz = np.arctan2(z, x) % (2 * np.pi) / (2 * np.pi)
    for (nx, nz, g, der) in ((1, 0, d, w), (-1, 0, d, w), (0, 1, w, d), (0, -1, w, d)):
        u, y = np.meshgrid(np.arange(-g / 2, g / 2 + .01, ad), np.arange(0, h, ad)); u, y = u.ravel(), y.ravel()
        p = np.c_[nx * der / 2 + u * abs(nz), y + y0, nz * der / 2 + u * abs(nx)]
        pi, pj = (y / .30).astype(int) % 64, ((u + g / 2) / .24).astype(int) % 32
        yan = (pr[pi, pj] > .55) & ((y / .30) % 1 > .4) & (((u + g / 2) / .24) % 1 > .3) & (g > .5) & camli
        r = np.where(yan[:, None], np.where(pr[pi, pj, None] > .85, CAM, (1., .8, .42)), renk * (.62 if h > 0 and camli and w < 1 else 1))
        ekle(p @ R.T + [x, 0, z], R @ np.array([nx, 0, nz], float), r, yan * .95, faz)
    u, v = np.meshgrid(np.arange(-w / 2, w / 2 + .01, ad), np.arange(-d / 2, d / 2 + .01, ad)); u, v = u.ravel(), v.ravel()
    kenar = (np.abs(u) > w / 2 - .1) | (np.abs(v) > d / 2 - .1)
    ekle(np.c_[u, 0 * u + h + y0, v] @ R.T + [x, 0, z], UST, renk, .02 + .6 * kenar, faz)

def su_mu(x, z): return x < -2.2 and abs(z) < 3.6
def mahalle(n):
    yer = []
    for _ in range(9000):
        r, a = 7.9 * np.sqrt(RNG.random()), RNG.random() * 2 * np.pi; x, z = r * np.cos(a), r * np.sin(a)
        if r < 2.1 or su_mu(x - .5, abs(z) - .5) or (abs(z) < 2.8 and x > 3.0) or any((x - q[0]) ** 2 + (z - q[1]) ** 2 < 1.45 for q in yer): continue
        renk = [(.50, .22, .95), (.85, .2, .65), (.18, .5, .85), (.32, .25, .75)][RNG.integers(4)]
        yer.append((x, z, .5 + 2.9 * RNG.random() ** 1.6 * (1 - r / 10.5), renk))
        if len(yer) >= n: break
    return yer

istanbul()
P, N, C, E, F = (np.concatenate(k) for k in zip(*SEHIR)); SEHIR.clear()
kutu(0, 0, 1.7, .62, .78, (1., .12, .16), 0., 0., .18); TRAM = tuple(np.concatenate(k) for k in zip(*SEHIR)); SEHIR.clear()

# plagin yuzeyi: duz disk, oluklar, su, etiket, yol, altin kenar
g = np.arange(-10.4, 10.4, .055); DX, DZ = (q.ravel() for q in np.meshgrid(g, g)); DR = np.hypot(DX, DZ)
ok = DR < 10.4; DX, DZ, DR = DX[ok], DZ[ok], DR[ok]; DA = np.arctan2(DZ, DX)
SU = (DX < -2.2) & (np.abs(DZ) < 3.6) & (DR < 8.3)
KA = np.arange(0, 2 * np.pi, .005); KY = np.arange(-.9, 0, .08); KA, KY = (q.ravel() for q in np.meshgrid(KA, KY))

FN = ImageFont.truetype("/usr/share/fonts/truetype/jetbrains-mono/JetBrainsMono-Bold.ttf", 8)
HARF = " .:-;=+*ox#%8&@~"
def _harf(c):
    im = Image.new("L", (HX, HY)); ImageDraw.Draw(im).text((0, -2), c, font=FN, fill=255); return np.asarray(im) / 255.
ATLAS = np.stack([_harf(c) for c in HARF])
SATIR, SUTUN = np.mgrid[0:GH, 0:GW]; RAST = RNG.random((GH, GW))
YAGMUR = [(RNG.integers(GW), RNG.random(), .25 + .5 * RNG.random(), RNG.integers(5, 14)) for _ in range(75)]

def igne(t):
    """Kol: pivot sagda arkada, uc plagin on sag oluguna iner."""
    in_ = yumusak(t, .1, 1.1) * (1 - yumusak(t, 18.9, 19.8))
    pv = np.array([10.2, 2.0, 7.6]); uc = np.array([8.75 + .5 * (1 - in_) - .35 * t / SURE, .15 + 2.2 * (1 - in_), -2.4])
    dirsek = np.array([10.0, 1.6 + 1.2 * (1 - in_), .6]); u = np.linspace(0, 1, 260)[:, None]
    yol = np.r_[pv + (dirsek - pv) * u, dirsek + (uc - dirsek) * u]
    a = np.arange(0, 6.28, .7); hal = np.stack([np.cos(a), np.sin(a), 0 * a], 1) * .13
    p = (yol[:, None] + hal[None]).reshape(-1, 3); n = np.repeat(hal[None] / .13, len(yol), 0).reshape(-1, 3)
    q = RNG_UC * [.5, .4, .9] + uc + [0, .35, .2]
    y = np.arange(-.9, 2.3, .07); a = np.arange(0, 6.28, .08); a, y = (k.ravel() for k in np.meshgrid(a, y))
    b = np.c_[pv[0] + .55 * np.cos(a), y, pv[2] + .55 * np.sin(a)]
    return (np.r_[p, q, b], np.r_[n, np.broadcast_to(UST, q.shape), np.c_[np.cos(a), 0 * a, np.sin(a)]],
            np.r_[np.tile((.80, .72, 1.), (len(p), 1)), np.tile(PEMBE, (len(q), 1)), np.tile((.55, .4, .8), (len(b), 1))],
            np.r_[np.full(len(p), .35), np.full(len(q), .8), np.full(len(b), .1)])
RNG_UC = RNG.random((900, 3)) - .5

def sahne(t):
    Rm = plak(t); acik = yumusak(t, .3, 2.5) * (1 - .75 * yumusak(t, 18.3, 19.9)); vurus = np.exp(-((t % .625) / .16)) * (1.2 < t < 18.5)
    p = P.copy(); yk = yuksel(t, F); p[:, 1] *= yk; gor = yk > .02
    parca = [((p @ Rm.T)[gor], (N @ Rm.T)[gor], C[gor], (E * (.75 + .35 * vurus))[gor], 0)]
    # disk
    parlak = np.abs(np.cos(np.arctan2(DZ, DX) - 2 * np.pi * t / 20 - .9)) ** 14        # sabit isik yansimasi
    oluk = .5 + .5 * np.cos(DR * 2 * np.pi / .32)
    c = (.07 + .20 * oluk + .55 * parlak * oluk)[:, None] * np.array([.62, .34, 1.])
    dalga = .32 + .22 * np.sin(DX * 5 + t * 2.2 + 2 * np.sin(DZ * 2.3 - t)) ; c = np.where(SU[:, None], dalga[:, None] * np.array([.12, .75, 1.]) * (.25 + .75 * acik), c)
    et = DR < 2.0; c = np.where(et[:, None], np.array(PEMBE) * (.38 + .25 * (np.abs(DR - 1.7) < .1))[:, None], c)
    yol = (DR > 8.55) & (DR < 9.3); c = np.where(yol[:, None], np.array([.16, .10, .26]), c)
    lamba = ((np.abs(DR - 8.5) < .07) | (np.abs(DR - 9.38) < .07)) & ((DA * 9.55 % 1) < .32); c = np.where(lamba[:, None], np.array(ALTIN) * (.25 + .85 * acik), c)
    ta = -2.35 + 1.25 * t / SURE; dw = DA - 2 * np.pi * t / 20                             # tramvay fari yolu aydinlatir
    on = (np.angle(np.exp(1j * (dw - ta))) - .1); far = yol * (on > 0) * np.exp(-np.maximum(on, 0) * 5) * acik
    c = c + far[:, None] * np.array([1., .8, .45]) * .9
    parca.append((np.c_[DX, 0 * DX, DZ] @ Rm.T, None, c, None, SU * 15))
    nokta = ((KA * 60 / 2 / np.pi) % 1 < .5) & (KY > -.62) & (KY < -.2)
    c = np.where(nokta[:, None], np.array(ALTIN) * (.55 + .4 * vurus), np.array([.26, .13, .4]))
    parca.append((np.c_[10.4 * np.cos(KA), KY, 10.4 * np.sin(KA)] @ Rm.T, None, c, None, 0))
    # tramvay
    tp, tn, tc, te, _ = TRAM; b = -(ta + np.pi / 2); R = np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]])
    ty = yumusak(t, 1.0, 2.0) * (1 - yumusak(t, 18.2, 19.0))
    if ty > .02: parca.append((tp * [1, ty, 1] @ R.T + [8.92 * np.cos(ta), 0, 8.92 * np.sin(ta)], tn @ R.T, tc, te + .2, 0))
    parca.append(igne(t) + (0,))
    X, Y, D, K, G = [], [], [], [], []
    isik = np.array([.45, .55, -.70])
    for q, n, c, e, h in parca:
        x, y, d = kamera(q)
        if n is not None:
            c = c * (np.clip(.22 + .62 * np.clip(n @ isik, 0, 1) + .22 * np.clip(-n[:, 0], 0, 1), 0, 1) + e)[:, None]
        X.append(x); Y.append(y); D.append(d); K.append(c); G.append(np.broadcast_to(h, len(x)))
    X = (np.concatenate(X) / HX).astype(int); Y = (np.concatenate(Y) / HY).astype(int); D, K, G = map(np.concatenate, (D, K, G))
    m = (X >= 0) & (X < GW) & (Y >= 0) & (Y < GH); idx, D, K, G = (Y * GW + X)[m], D[m], K[m], G[m]
    zb = np.full(GW * GH, 1e9); np.minimum.at(zb, idx, D)
    m = D <= zb[idx] + .10; idx, K, G = idx[m], K[m], G[m]                                # on yuzeyin ortalamasi
    say = np.bincount(idx, minlength=GW * GH); renk = np.stack([np.bincount(idx, K[:, i], GW * GH) for i in range(3)], 1) / np.maximum(say, 1)[:, None]
    ozel = np.zeros(GW * GH, int); ozel[idx] = G
    dolu = (say > 0).reshape(GH, GW); renk = renk.reshape(GH, GW, 3); ozel = ozel.reshape(GH, GW)
    # arka plan: hilal, yildiz, yagmur, plagin isigi
    px, py = SUTUN * HX, SATIR * HY
    a = np.zeros((GH, GW, 3)) + np.array([.055, .025, .11]) * (.6 + .8 * RAST[..., None])
    a += (np.exp(-((px - 540) / 470) ** 2 - ((py - 800) / 330) ** 2) * .30 * acik)[..., None] * np.array([.75, .2, .8])
    a[(RAST > .993) & (SATIR < 70)] += .55 * (.6 + .4 * np.sin(3 * t + 40 * RAST[(RAST > .993) & (SATIR < 70)]))[:, None]
    for x, f, h, b in YAGMUR:
        y = int(((f + t * h) % 1) * (GH + b)); s = np.arange(max(0, y - b), min(GH, y))
        a[s, x] += ((s - (y - b)) / b * .30)[:, None] * np.array([.5, .4, 1.])
    ay = np.hypot(px - 835, py - 235); golge = np.hypot(px - 873, py - 215)
    a += (np.exp(-(ay / 150) ** 2) * .30)[..., None] * np.array([1., .8, .6])
    a = np.where(((ay < 92) & (golge > 78))[..., None], np.array([1., .92, .72]) * (.82 + .18 * RAST[..., None]), a)
    a = np.where(dolu[..., None], renk, a); a = np.clip(a, 0, 1.25)
    par = a.max(2); h = np.clip((par ** .75 * 14 + (RAST - .5) * 1.6), 1, 14).astype(int); h = np.where(dolu & (ozel > 0), ozel, h)
    # karakterler + altlarinda hafif dolgu: sekiller okunur kalsin
    mask = ATLAS[h].transpose(0, 2, 1, 3).reshape(GH * HY, GW * HX)
    b = np.repeat(np.repeat(a, HY, 0), HX, 1); return b * (.42 + .95 * mask[..., None])

def kare(i):
    t = i / FPS; a = np.clip(sahne(t), 0, 1)[:1248]
    im = Image.fromarray((a * 255).astype(np.uint8)); k = im.resize((270, 312), Image.BOX); k2 = Image.fromarray((np.asarray(k) / 255. ** 1) .__pow__(2).__mul__(255).astype(np.uint8))
    ha = sum(np.asarray(q.filter(ImageFilter.GaussianBlur(r)).resize(im.size, Image.BILINEAR)).astype(float) * w for q, r, w in ((k, 2, .35), (k2, 9, .75)))
    a = np.clip(a * 255 + ha, 0, 255).astype(np.uint8)
    tam = Image.new("RGB", (1080, 1920)); tam.paste(Image.fromarray(a), (0, 0))
    return panel(tam, t, KOD, "gece_plagi.py", SURE, 13).tobytes()
KOD = open(__file__, encoding="utf-8").read().split("bolum basi ---\n", 1)[1].split("# --- ekranda akan bolum sonu", 1)[0].rstrip()

def muzik(yol):
    """Ozgun beste: 96 bpm, Re hicaz synthwave. Disaridan hicbir ses kullanilmaz."""
    sr = 44100; N_ = int(sr * SURE); t = np.arange(N_) / sr; r = np.random.default_rng(7); vur = .625
    hz = lambda m: 440 * 2 ** ((m - 69) / 12); L = np.zeros(N_); Rr = np.zeros(N_); dav = np.zeros(N_); yan = np.ones(N_)
    def koy(h, bas, s, g=1.):
        i = int(bas * sr); s = s[:N_ - i]; h[i:i + len(s)] += s * g
    def testere(f, x, n): return sum(np.sin(2 * np.pi * f * k * x) / k for k in range(1, n))
    x = np.arange(int(.35 * sr)) / sr; kick = np.sin(2 * np.pi * (46 * x + 9 * (1 - np.exp(-x * 28)))) * np.exp(-x * 9)
    gur = r.standard_normal(len(x)); snare = (gur * .5 + np.sin(2 * np.pi * 185 * x)) * np.exp(-x * 15) * .55
    hh = np.diff(r.standard_normal(2600), prepend=0) * np.exp(-np.arange(2600) / 420) * .10
    for b in range(2, 30):
        koy(dav, b * vur, kick if b % 2 == 0 else snare, .75)
        yan *= 1 - .45 * np.exp(-np.maximum(t - b * vur, 0) * 9) * (t >= b * vur) * (b % 2 == 0)
        koy(dav, (b + .5) * vur, hh); koy(dav, b * vur, hh, .5)
    akor = [(38, (62, 66, 69)), (38, (62, 66, 69)), (39, (63, 67, 70)), (39, (63, 67, 70)), (43, (62, 67, 70)), (36, (60, 63, 67)), (39, (63, 67, 70)), (38, (62, 66, 69))]
    for j, (kok, us) in enumerate(akor):
        b0 = j * 4 * vur; z = np.clip((t - b0 + .15) / .4, 0, 1) * np.clip((b0 + 2.75 - t) / .4, 0, 1)
        for m in us:
            for d, s in ((-.08, .85), (.08, .15)):
                q = testere(hz(m + d), t + m, 7) * z * .040; L += q * s; Rr += q * (1 - s)
        for k in range(8):
            if j == 0 and k < 4: continue
            x = np.arange(int(.30 * sr)) / sr; q = testere(hz(kok + (12 if k % 4 == 3 else 0)), x, 9) * np.exp(-x * 6) * np.clip(x / .004, 0, 1) * .24
            koy(L, b0 + k * vur / 2, q); koy(Rr, b0 + k * vur / 2, q)
    ezgi = [(8, 74, 1.5), (9.5, 75, .5), (10, 78, 2), (12, 79, 1), (13, 78, .5), (13.5, 75, .5), (14, 74, 2), (16, 79, 1), (17, 81, 1), (18, 82, 1.5), (19.5, 81, .5),
            (20, 79, 1), (21, 78, 1), (22, 75, 2), (24, 78, 1), (25, 75, 1), (26, 72, 1), (27, 75, 1), (28, 74, 3.5)]
    for b, m, u in ezgi:
        x = np.arange(int((u * vur + .25) * sr)) / sr; e = np.clip(x / .03, 0, 1) * np.clip((u * vur + .25 - x) / .25, 0, 1)
        q = testere(hz(m) * 1, x + .0011 * np.sin(2 * np.pi * 5.2 * x) * np.clip(x * 2, 0, 1), 5) * e * .11; koy(L, b * vur, q, .8); koy(Rr, b * vur, q)
        koy(L, b * vur + .47, q, .28); koy(Rr, b * vur + .31, q, .22)
    n2 = 1 << 20; ns = int(1.8 * sr)
    def yanki(s):
        ir = np.convolve(r.standard_normal(ns), np.ones(7) / 7, "same") * np.exp(-np.arange(ns) / sr * 3.2); ir /= np.sqrt((ir ** 2).sum())
        return s + .30 * np.fft.irfft(np.fft.rfft(s, n2) * np.fft.rfft(ir, n2), n2)[:N_]
    cit = np.zeros(N_); q = r.integers(0, N_ - 60, 260)
    for i in q: cit[i:i + 40] += r.standard_normal(40) * np.exp(-np.arange(40) / 8) * r.random() ** 3 * .22    # plak citirtisi
    x = np.arange(int(.3 * sr)) / sr; koy(cit, 1.05, np.sin(2 * np.pi * 70 * x) * np.exp(-x * 22), .5)           # igne plaga degdi
    S = np.stack([yanki(L * yan), yanki(Rr * yan)], 1) * np.clip((t - .9) / .5, 0, 1)[:, None] + dav[:, None] * .8
    S = np.tanh(S * 1.1) * np.clip((19.2 - t) / 1.2, 0, 1)[:, None] + cit[:, None]; S = S / np.abs(S).max() * .8
    with wave.open(yol, "wb") as w: w.setnchannels(2); w.setsampwidth(2); w.setframerate(sr); w.writeframes((S * 32767).astype("<i2").tobytes())

if __name__ == "__main__":
    cikti = sys.argv[1]
    if cikti.endswith(".png"): Image.frombytes("RGB", (1080, 1920), kare(int(float(sys.argv[2]) * FPS))).save(cikti); sys.exit()
    ses = cikti + ".wav"; muzik(ses)
    ff = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1080x1920", "-r", str(FPS), "-i", "-", "-i", ses,
        "-c:v", "libx264", "-crf", "23", "-preset", "veryfast", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-af", "loudnorm=I=-14:TP=-1.5",
        "-ar", "44100", "-t", str(SURE), "-movflags", "+faststart", cikti], stdin=subprocess.PIPE)
    with Pool() as p:
        for b in p.imap(kare, range(int(FPS * SURE)), chunksize=4): ff.stdin.write(b)
    ff.stdin.close(); sys.exit(ff.wait())
