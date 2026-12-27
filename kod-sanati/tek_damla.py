"""Tek Damla: murekkep -> ebru -> lale -> goz -> kubbe -> galaksi. 24 sn, 1080x1920.
python3 tek_damla.py cikti.mp4  |  python3 tek_damla.py kare.png 9.5"""
import subprocess, sys, wave
from multiprocessing import Pool
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

W, H, FPS, SURE, N = 1080, 1920, 30, 24.0, 270000
MX, MY = 540, 700
R = np.random.default_rng(1500)
U, V, S = R.random(N), R.random(N), R.normal(size=N)      # her tanenin kaderi
yum = lambda x: (lambda q: q * q * (3 - 2 * q))(np.clip(x, 0, 1))
gec = lambda t, a, b: yum((t - a) / (b - a))

_b = [(0., 0., 150., 1)] + [(R.normal(0, 210), R.normal(0, 250), R.uniform(75, 150), i % 2) for i in range(30)]
DAMLA = [(x, y, r, m, .7 if i == 0 else 1.5 + i * .075) for i, (x, y, r, m) in enumerate(_b)]
_p = np.array([r * r * m for _, _, r, m, _ in DAMLA]); SAHIP = np.sort(R.choice(len(DAMLA), N, p=_p / _p.sum()))

# --- ekranda akan bolum basi ---
def ebru(t):
    """Her damla, oncekileri kenara iter."""
    x, y = np.zeros(N), np.zeros(N)
    for i, (cx, cy, r, renk, an) in enumerate(DAMLA):
        r = r * gec(t, an, an + 1.1) + 1e-3
        dx, dy = x - cx, y - cy
        it = np.sqrt(1 + r * r / (dx**2 + dy**2 + 1))
        eski = SAHIP < i
        x = np.where(eski, cx + dx * it, x)
        y = np.where(eski, cy + dy * it, y)
        yeni = SAHIP == i
        a, q = 2 * np.pi * U[yeni], r * np.sqrt(V[yeni])
        x[yeni] = cx + q * np.cos(a)
        y[yeni] = cy + q * np.sin(a)
    tarak = 95 * gec(t, 3.6, 5.4)        # biz ile tarama
    y = y + tarak * np.sin(x / 62)
    x = x + tarak * .8 * np.sin(y / 88)
    return x, y

def lale():
    """Suyun ustunde acan cicek."""
    k = (U * 5).astype(int) - 2          # bes tac yaprak
    u = V ** .8
    v = np.sin(np.pi * (R.random(N) - .5))    # kenarda yogun
    en = 92 * np.sin(np.pi * u ** .62) ** .9
    x = k * (34 * np.sin(np.pi * u ** .7) + 62 * u ** 3)
    x = x + v * en * (1 - .12 * abs(k))
    y = 60 - (400 - 26 * abs(k)) * u
    sap = R.random(N) < .20              # sap ve iki yaprak
    s, c = V, R.integers(-1, 2, N)
    kal = 4 + 20 * abs(c) * np.sin(3.1 * s)
    ex = c * 150 * s ** 1.6 + S * kal
    ey = 450 - (390 - 130 * abs(c)) * s
    return np.where(sap, ex, x), np.where(sap, ey, y)

def goz():
    """Lale kapanir, biri sana bakar."""
    a, q = 2 * np.pi * U, V
    lif = .07 * np.sin(a * 47) + .05 * np.sin(a * 113)
    r = 64 + 112 * (q ** .8 + lif * q)   # iris lifleri
    tur = R.random(N)
    r = np.where(tur < .22, 174 + 3 * S, r)       # halka
    r = np.where(tur < .12, 60 * np.sqrt(q), r)   # bebek
    x, y = r * np.cos(a), r * np.sin(a)
    kx = 760 * (U - .5)
    ust = -178 * (1 - (kx / 382) ** 2) ** .8      # kapaklar
    alt = 128 * (1 - (kx / 382) ** 2) ** .9
    kap = np.clip(1 - (x / 382) ** 2, 0, 1)   # kapak ortusu
    tasan = (y < -170 * kap ** .8) | (y > 122 * kap ** .9)
    y = np.where(tasan, y * R.uniform(-.95, .95, N), y)
    boy = 74 * V * (.5 + abs(kx) / 420)           # kirpik
    no = np.round(U * 74)
    kir = no / 74 * 740 - 370 + 5 * np.sin(no * 12.9)
    boy = boy * (.8 + .3 * np.sin(no * 78.2))
    kuy = -178 * (1 - (kir / 382) ** 2) ** .8
    for lo, hi, X, Y in (
        (.50, .62, kx, ust + 3 * S),
        (.62, .67, kx, alt + 2 * S),
        (.67, .75, kir + kir * boy**1.5 / 3300, kuy - boy),
        (.75, .81, kx * 1.06, ust - 46 + 5 * S),
        (.81, .90, kx * 1.1, ust - 170 + 15 * S + kx * .06)):
        m = (tur > lo) & (tur <= hi)
        x, y = np.where(m, X, x), np.where(m, Y, y)
    return x, y

def kubbe():
    """Goz bebeginin icinde bir gokyuzu daha."""
    q, w = V, R.random(N) - .5
    ic, dis = halka(16, 28, 120), halka(40, 170, 408)
    tur = R.random(N)
    r = np.where(tur < .16, ic, dis)
    dil = np.where(tur < .16, 16, 40)
    kvr = kivrim(q, tur) * w_isaret(w)
    a = (np.floor(U * dil) + .5 + kvr) / dil
    for lo, hi, rr in ((.60, .66, 138), (.66, .72, 156),
                       (.72, .78, 420), (.78, .82, 512)):
        r = np.where((tur > lo) & (tur <= hi), rr + 2 * S, r)
    pen = tur > .82                      # kirk pencere, kirk isik
    kem = .30 * np.sqrt(np.clip(1 - q ** 3, 0, 1))
    pa = (np.floor(U * 40) + .5 + 2 * w * kem) / 40
    a = np.where(pen, pa, a)
    r = np.where(pen, 434 + 64 * q, r)
    return r, 2 * np.pi * a, pen

def galaksi(t):
    """Damla buyudu, evren oldu."""
    kol = np.floor(U * 3)                # uc sarmal kol
    r = 14 + 520 * V ** 1.5
    a = kol * 2.094 + 2.5 * np.log(r / 14)
    a = a + S * (.16 + 26 / r) + (t - 18) * 60 / (r + 90)
    egim = 1.12 * gec(t, 19, 22.5)       # kamera yana yatar
    z = R.normal(0, 1, N) * (6 + 46 * np.exp(-r / 60))
    x, y = r * np.cos(a), r * np.sin(a)
    y = y * np.cos(egim) + z * np.sin(egim)
    uzak = 1 - .80 * gec(t, 20.5, 24)    # ve uzaklasiriz
    return x * uzak, y * uzak
# --- ekranda akan bolum sonu ---

w_isaret = lambda w: np.where(w > 0, 1, -1)
halka = lambda n, a, b: a + (b - a) * V
def kivrim(q, tur):
    """Kemerli dilim deseni: ic ice uc sivri yaprak."""
    k = np.floor(tur * 997 % 3) / 3; return (.46 - .40 * k) * np.sin(np.pi * np.clip(q * (1 + .25 * k), 0, 1) ** .75)

def tohumlu(f, s, *a):
    global R; R = np.random.default_rng(s); return f(*a)
def sirala(x, y):
    """Acisi yakin taneler komsu kalsin: gecisler iplik iplik akar."""
    return np.lexsort((np.hypot(x, y), np.round(np.arctan2(y, x) * 90)))
LX, LY = tohumlu(lale, 1); LX, LY = LX * 1.28, LY * 1.28 - 20; GX, GY = tohumlu(goz, 2); KR, KA, KP = tohumlu(kubbe, 3)
EX, EY = ebru(5.8); o_e = sirala(EX, EY)
def esle(x, y, o):
    s = sirala(x, y); i = np.empty(N, int); i[o] = s; return i
i_l = esle(LX, LY - 60, o_e); LX, LY = LX[i_l], LY[i_l]
i_g = esle(GX, GY, sirala(LX, LY - 60)); GX, GY = GX[i_g], GY[i_g]
gx0, gy0 = tohumlu(galaksi, 4, 18.); ko = np.lexsort((KR, np.round(KA * 90))); go = np.lexsort((np.hypot(gx0, gy0), np.round((np.arctan2(gy0, gx0) % (2 * np.pi)) * 90)))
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
    t = i / FPS; murek = isik = None; bebek = 0.
    if t < 14.4:                                                                             # murekkep, beyaz kagit
        if t < 5.8:
            x, y = ebru(t); gir = np.array([gec(t, d[4] - .05, d[4] + .25) for d in DAMLA])[SAHIP]; w = np.where(SAHIP == 0, 1, gir)
            if t < .75: d = t / .7; q = 15 * np.sqrt(V); x = q * np.cos(6.283 * U) * (1 - .25 * d); y = q * np.sin(6.283 * U) * (1 + .7 * d) - 660 * (1 - d * d); w = np.full(N, .035)
            elif t < 1.9: w = np.where(SAHIP == 0, w * (.06 + .94 * gec(t, .75, 1.8)), w)
        else:
            w = np.ones(N)
            if t < 8.: x, y = donus((EX, EY), (LX, LY), t, 5.8, 7.9, 95)
            elif t < 9.3: x, y = LX + 5 * np.sin(LY / 90 + t * 2), LY + 3 * np.sin(LX / 60 + t * 1.6)
            else: x, y = donus((LX + 5 * np.sin(LY / 90 + 18.6), LY + 3 * np.sin(LX / 60 + 14.88)), (GX, GY), t, 9.3, 11.2, 110)
            z = np.exp(3.2 * gec(t, 12.2, 14.4) ** 1.25); x, y = x * z, y * z; bebek = 60 * z * gec(t, 10.9, 11.4) if t < 12.2 else 60 * z
            w = w / z ** .55 * (1 - .5 * gec(t, 6.6, 7.8) * (1 - gec(t, 9.6, 11)))
        d = basla(x, y, w); D = .55 * d + 1.05 * bul(d, 1.1, 6.) + .35 * bul(d, 12, 3.)
        if .7 < t < 3.2:                                                                     # sudaki halkalar
            for k in range(4):
                r = (t - .7 - k * .16) * 330
                if r > 0: D += .20 * np.exp(-((MES - r) / (3 + r * .012)) ** 2) * max(0, 1 - (t - .7) / 2.4)
        murek = KAGIT[..., None] * np.exp(-D[..., None] * np.array([1., .97, .90], np.float32))
    if t > 12.6:                                                                             # isik, karanlik
        a = np.full((H, W, 3), 0., np.float32) + np.array([.012, .012, .020], np.float32)
        gor = gec(t, 13., 15.2); altin = np.array([1., .74, .34]); beyaz = np.array([.86, .90, 1.])
        kx, ky = (lambda rr, aa: (rr * np.cos(aa), rr * np.sin(aa)))(KR * (.12 + .88 * gec(t, 12.8, 15.4)) * (1 + .05 * gec(t, 15.4, 18)), KA + .16 * (t - 15) * np.where(KR < 165, -1, 1))
        if t < 17.8: x, y = kx, ky; ge = 0.
        else:
            g = tohumlu(galaksi, 4, t); x, y = donus((kx, ky), g, t, 17.8, 19.8, 70); ge = gec(t, 17.8, 19.8)
        sic = np.clip(np.where(KP, .95, .22) * (1 - ge) + ge * np.exp(-np.hypot(x, y) / (70 + 170 * (1 - .8 * gec(t, 20.5, 24)))) * 1.25, 0, 1) * gec(t, 14.6, 16.2)
        kir = np.where(KP, 1.25 + .5 * np.sin(t * 3 + np.floor(KA * 6.37) * 1.7), .85) * (1 - ge) + ge
        for c in range(3):
            L = basla(x, y, (beyaz[c] * (1 - sic) + altin[c] * sic) * kir * gor); a[..., c] += .34 * L + .42 * bul(L, 1.2, 5.) + .55 * bul(L, 16, 2.)
        yp = gec(t, 18.2, 21)
        if yp > 0:
            sy, sx, sb = YILDIZ.T; p = sb ** 4 * yp * (.6 + .4 * np.sin(t * 2.5 + sb * 60)); q = np.zeros((H, W), np.float32); q[(sy * H).astype(int), (sx * W).astype(int)] = p; a += (q + 2.5 * bul(q, 1.3))[..., None] * .9
        isik = 1 - np.exp(-1.25 * a); isik *= 1 - .92 * gec(t, 23.3, 24)
    if murek is None: im = isik
    else:
        m = np.clip((bebek - MES) / (2 + bebek * .03) + .5, 0, 1)[..., None] if bebek > 0 else 0.
        im = murek * (1 - m) + (isik if isik is not None else np.array([.012, .012, .020])) * m
        if bebek > 0 and t < 13.4: im = im + (np.exp(-(((XX - MX + 22 * bebek / 60) ** 2 + (YY - MY + 24 * bebek / 60) ** 2) / (11 * bebek / 60) ** 2)) * .85 * gec(t, 11, 11.5) * (1 - gec(t, 12.4, 13.3)))[..., None]   # gozdeki pirilti
    im = Image.fromarray((np.clip(im, 0, 1) * 255).astype(np.uint8)); koyu = t > 13.55
    # kod: sahneyle es zamanli akar
    ust = Image.new("L", (W, H)); dr = ImageDraw.Draw(ust); s = np.interp(t, CAPA_T, CAPA_L); on = int(s); y0 = 1590
    for j in range(on - 9, on + 6):
        if 0 <= j < len(KOD):
            y = y0 + (j - s) * 36; f = np.clip(1 - abs(y - y0 + 40) / 250, 0, 1) ** .7 * gec(t, .0, .6) * (1 - gec(t, 23.2, 23.9))
            dr.text((70, y), f"{j + 1:3d}", font=FONT, fill=int(110 * f)); dr.text((140, y), KOD[j], font=FONT, fill=int((255 if j == on else 185) * f))
    im.paste((226, 224, 218) if koyu else (22, 22, 26), (0, 0), ust); return im.tobytes()

def muzik(yol):
    """Ozgun ambient: Re hicaz, ney benzeri nefesli ses. Disaridan ses yok."""
    sr = 44100; n = int(sr * SURE); T = np.arange(n) / sr; r = np.random.default_rng(6); L, Rr, K = np.zeros(n), np.zeros(n), np.zeros(n); hz = lambda m: 440 * 2 ** ((m - 69) / 12); F2 = 1 << 21
    zarf = lambda a, b, c, d: np.clip((T - a) / b, 0, 1) * np.clip((c + d - T) / d, 0, 1)
    def bant(s, a, b): q = np.fft.rfft(s); f = np.fft.rfftfreq(len(s), 1 / sr); return np.fft.irfft(q * np.exp(-((np.log(f + 1) - np.log((a * b) ** .5)) / np.log(b / a) * 1.6) ** 2), len(s))
    for a, c, us in ((.8, 6, (38, 50, 57, 62)), (5.6, 9.6, (39, 51, 58, 63)), (9.2, 13, (43, 50, 58, 62)), (13.2, 18, (38, 50, 57, 62, 66)), (17.6, 21, (39, 55, 58, 63, 67)), (20.6, 24, (38, 50, 57, 62, 66, 69))):
        z = zarf(a, 1.6, c, 1.2)
        for m in us:
            for d, s in ((-.07, .8), (.0, .5), (.07, .2)):
                q = sum(np.sin(2 * np.pi * hz(m + d) * h * T + m * h + 6 * d) / h ** 2.3 for h in range(1, 6)) * z * .035 * (1 + .25 * np.sin(T * .9 + m)); L += q * s; Rr += q * (1 - s)
    nef = bant(r.standard_normal(n), 900, 2600); nef /= nef.std()
    for a, d, m, m0 in ((2.0, 1.6, 74, 73), (3.6, .8, 75, 74), (4.4, 1.5, 78, 75), (6.2, 1.2, 79, 78), (7.4, .7, 78, 79), (8.1, 1.3, 75, 78), (9.6, 2.4, 74, 75), (14.6, 1.3, 81, 79), (15.9, .8, 82, 81), (16.7, 1.5, 81, 82), (18.4, 1.0, 79, 81), (19.4, .8, 78, 79), (20.2, .8, 75, 78), (21., 2.4, 74, 75)):
        u = T - a; p = m0 + (m - m0) * np.clip(u / .12, 0, 1); f = hz(p + .16 * np.sin(2 * np.pi * 4.8 * T) * np.clip((u - .4) / .8, 0, 1)); fz = 2 * np.pi * np.cumsum(f) / sr; z = zarf(a, .16, a + d, .28) * (.85 + .15 * np.sin(2 * np.pi * 4.8 * T))
        q = (np.sin(fz) + .42 * np.sin(2 * fz) + .20 * np.sin(3 * fz) + .07 * nef) * z * .105; L += q; Rr += q * .85
    u = np.maximum(T - .7, 0); K += np.sin(2 * np.pi * (520 * u + 900 * u * u * (u < .09) + (u >= .09) * 162 * (u - .045))) * np.exp(-u * 17) * (T > .7) * .5     # damla
    for a in np.r_[1.55:3.8:.15]: u = np.maximum(T - a, 0); f = r.uniform(600, 1500); K += np.sin(2 * np.pi * (f * u + 1800 * u * u)) * np.exp(-u * 32) * (T > a) * .09
    for a, g in ((.7, .35), (13.4, .95), (19.4, .6)): u = np.maximum(T - a, 0); K += np.sin(2 * np.pi * (36 * u + 5 * (1 - np.exp(-u * 9)))) * np.exp(-u * 1.7) * (T > a) * g * .6
    sup = r.standard_normal(n) * np.clip((T - 11.6) / 1.8, 0, 1) ** 2.5 * (T < 13.4); sup = bant(sup, 300, 4000); K += sup * .30
    for j in range(40): a = 14.8 + j * .078; u = np.maximum(T - a, 0); f = hz((74, 78, 81, 86)[j % 4] + 12); q = np.sin(2 * np.pi * f * u) * np.exp(-u * 6) * (T > a) * .022; L += q * (j % 2); Rr += q * (1 - j % 2)   # kirk pencere
    ns = int(4 * sr)
    def yanki(s): ir = np.convolve(r.standard_normal(ns), np.ones(9) / 9, "same") * np.exp(-np.arange(ns) / sr * 1.5); ir /= np.sqrt((ir ** 2).sum()); return s + .75 * np.fft.irfft(np.fft.rfft(s, F2) * np.fft.rfft(ir, F2), F2)[:n]
    A = np.stack([yanki(L + K), yanki(Rr + K)], 1); A = np.tanh(A * 1.3) * np.clip((SURE - T) / 1.4, 0, 1)[:, None]; A = A / np.abs(A).max() * .85
    with wave.open(yol, "wb") as w: w.setnchannels(2); w.setsampwidth(2); w.setframerate(sr); w.writeframes((A * 32767).astype("<i2").tobytes())

if __name__ == "__main__":
    cikti = sys.argv[1]
    if cikti.endswith(".png"): Image.frombytes("RGB", (W, H), kare(int(float(sys.argv[2]) * FPS))).save(cikti); sys.exit()
    muzik(cikti + ".wav")
    ff = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-i", cikti + ".wav", "-c:v", "libx264", "-crf", "20", "-preset", "veryfast",
        "-maxrate", "16M", "-bufsize", "28M", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-af", "loudnorm=I=-15:TP=-1.5", "-ar", "44100", "-t", str(SURE), "-movflags", "+faststart", cikti], stdin=subprocess.PIPE)
    with Pool(4) as p:
        for b in p.imap(kare, range(int(FPS * SURE)), chunksize=6): ff.stdin.write(b)
    ff.stdin.close(); sys.exit(ff.wait())
