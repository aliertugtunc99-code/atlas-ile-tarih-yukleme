"""Neon Whale: kambur balina sudan firlar, ayin onunde asili kalir, 4.89. saniyede sirtustu suya duser, okyanus yildizlara donusur.
13.05 sn = 147.1 BPM'de 8 olcu, dongu, 1080x1920, SESSIZ.  python3 neon_whale.py cikti.mp4  |  python3 neon_whale.py kare.png 3.3"""
import re, subprocess, sys
from multiprocessing import Pool
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from scipy.interpolate import CubicSpline, PchipInterpolator

W, H, FPS = 1080, 1920, 30
BAR = 240 / 147.1; T = 8 * BAR; CIK = BAR; DROP = 3 * BAR; KARE = round(T * FPS)
R = np.random.default_rng(52)                          # 52 hertz: dunyanin en yalniz balinasi
def ease(t, a, b): x = np.clip((t - a) / (b - a), 0, 1); return x * x * (3 - 2 * x)

# --- on screen ---
SPINE = [0, .04, .12, .25, .38, .5, .65, .8, .92, 1]
GIRTH = [.04, .34, .62, .90, 1, .92, .64, .34, .15, .09]

def body(s, a):
    """Forty tons, drawn as one curve."""
    g = np.interp(s, SPINE, GIRTH)
    y, z = g * np.sin(a), g * np.cos(a)
    y = y * np.where(y < 0, .95, .72)
    return 4.2 - 8.4 * s, y, z

def swim(x, y, t, power):
    """The wave starts small, ends at the tail."""
    s = (4.2 - x) / 8.4
    kick = np.sin(np.pi * t / BAR - 3.2 * s)
    return y + power * .9 * s ** 2.2 * kick

def ripple(d, age):
    """The ocean remembers every fall."""
    front = d - 5.5 * age
    fade = np.exp(-(front / 2.4) ** 2 - .6 * age)
    return fade * np.cos(2.6 * front)

def bubble_net(born, t):
    """Humpbacks hunt with circles of light."""
    turn = 2 * np.pi * born / BAR
    x, z = 4.2 * np.cos(turn), 4.2 * np.sin(turn)
    return x, 1.9 * (t - born), z

def fall_back(v, t, g=5.2):
    """Into place."""
    return v * t - g * t * t / 2
# --- end ---

# ---- balina: yerel koordinat (x burun, y sirt, z yan)
_g = PchipInterpolator(SPINE, GIRTH)
def govde(s, a): x, y, z = body(s, a); k = _g(s) / np.maximum(np.interp(s, SPINE, GIRTH), 1e-6); return x, y * k + .10 * np.sin(np.pi * np.clip(s / .3, 0, 1)) * (np.sin(a) > 0) * 0, z * k
CYAN, BUZ, MOR, PEMBE, ALTIN = np.array([.05, .72, 1]), np.array([.55, .95, 1]), np.array([.45, .22, 1]), np.array([1, .16, .58]), np.array([1, .74, .30])
P = []                                                 # x y z, renk, parlaklik, kuyruk(1)/sag yuzgec(2)/sol(3)
def ekle(x, y, z, c, g, k=0): x = np.asarray(x, float); n = x.size; P.append((x.ravel(), np.broadcast_to(y, x.shape).ravel(), np.broadcast_to(z, x.shape).ravel(), np.broadcast_to(np.asarray(c, float), x.shape + (3,)).reshape(-1, 3), np.broadcast_to(g, x.shape).ravel(), np.full(n, k)))
def karis(a, b, k): k = np.clip(np.asarray(k)[..., None], 0, 1); return a * (1 - k) + b * k
s = np.linspace(.004, .99, 2600)
for a in np.linspace(-.12, np.pi + .12, 25): x, y, z = govde(s, a + .05 * np.sin(5 * s)); ekle(x, y, z, karis(CYAN, MOR, (s - .35) * 1.5), .50)
for a in np.linspace(np.pi + .25, 2 * np.pi - .25, 25):    # karin oluklari
    u = s * (.54 - .10 * abs(np.cos(a))) + .012; x, y, z = govde(u, a); ekle(x, y, z, karis(PEMBE, MOR, u * 1.7 - .25), .72)
    u = s[s > .5]; x, y, z = govde(u, a); ekle(x, y, z, MOR, .22 * (abs(np.cos(a)) * 2 % 1 > .3))
for q in np.linspace(.05, .97, 24): a = np.linspace(0, np.pi, 900); x, y, z = govde(np.full(900, q) + .02 * np.sin(a) ** 2, a); ekle(x, y, z, karis(CYAN, MOR, np.full(900, q)), .24)
for yan in (1, -1):                                    # agiz, goz, basindaki yumrular
    u = np.linspace(.005, .20, 1800); a = -.02 - 2.3 * np.clip(u - .10, 0, 1); a = a if yan == 1 else np.pi - a; x, y, z = govde(u, a); ekle(x, y, z * 1.01, BUZ, 1.5)
    r, q = .055 * R.random(1500) ** .5, 6.283 * R.random(1500); x, y, z = govde(np.full(1, .205), np.array([-.20 if yan == 1 else np.pi + .20])); ekle(x + r * np.cos(q), y + r * np.sin(q), z * 1.03, ALTIN, 1.6)
    for q in np.linspace(0, 6.283, 700)[None]: ekle(x + .11 * np.cos(q), y + .075 * np.sin(q), z * 1.03, ALTIN, 1.0)
for _ in range(44): u, a = R.uniform(.02, .15), R.uniform(.05, np.pi - .05); x, y, z = govde(np.full(130, u) + R.normal(0, .0016, 130), a + R.normal(0, .02, 130)); ekle(x, y, z, BUZ, 1.0)
h = np.linspace(0, 1, 500)                             # sirt yuzgeci
for k in np.linspace(0, 1, 11): x = -1.25 - .95 * k - .35 * h * (1 - k); y0 = .72 * _g((4.2 - x) / 8.4); ekle(x, y0 + h * .42 * np.sin(np.pi * k ** .7) - .03, 0 * h, CYAN, .8)
def kanat(L, on, arka, n=17):
    """h boyunca hucum ve firar kenari arasinda teller."""
    h = np.linspace(0, 1, 2200)
    for i, k in enumerate(np.linspace(0, 1, n)): yield h, on(h) * (1 - k) + arka(h) * k, L * h, 1.5 if i in (0, n - 1) else .55, k
for yan, kod in ((1, 2), (-1, 3)):                     # gogus yuzgecleri: govdenin ucte biri
    on = lambda h: .36 * (1 - h ** 3) - 1.05 * h ** 1.8 + .035 * np.sin(38 * h) * (1 - h); arka = lambda h: -.42 * (1 - h ** 4) ** .8 - 1.10 * h ** 1.8
    for h, x, z, g, k in kanat(3.0, on, arka): ekle(x, 0 * h, yan * z, karis(BUZ, CYAN, h * 1.4), g, kod)
    for q in np.linspace(.06, .97, 17): k = np.linspace(0, 1, 240); ekle(on(q) * (1 - k) + arka(q) * k, 0 * k, np.full(240, yan * 3.0 * q), CYAN, .30, kod)
    on = lambda h: .30 - 1.02 * h ** 1.35; arka = lambda h: -.50 - .12 * np.sin(np.pi * h) - .22 * h + .30 * np.exp(-(h / .10) ** 2) - .02 * np.sin(44 * h) * (1 - h)
    for h, x, z, g, k in kanat(1.75, on, arka, 15): m = on(h) > arka(h); ekle((-4.2 + x)[m], 0 * h[m], (yan * z)[m], karis(MOR, PEMBE, h[m] * 1.3), g, 1)
BX, BY, BZ, BC, BG, BK = [np.concatenate(q) for q in zip(*P)]
# deri: yalnizca derinlik icin yogun noktalar + hafif isilti
n = 330000; u, a = R.random(n), 6.283 * R.random(n); DX, DY, DZ = govde(u, a); DX, DY, DZ = DX, DY * .97, DZ * .97; DK = np.zeros(n)
for yan, kod in ((1, 2), (-1, 3)):
    h, k = R.random(50000), R.random(50000); x = (.36 * (1 - h ** 3) - 1.05 * h ** 1.8) * (1 - k) + (-.42 * (1 - h ** 4) ** .8 - 1.10 * h ** 1.8) * k; DX, DY, DZ, DK = np.r_[DX, x], np.r_[DY, 0 * h], np.r_[DZ, yan * 3 * h], np.r_[DK, 0 * h + kod]
    h, k = R.random(26000), R.random(26000); on, ar = .30 - 1.02 * h ** 1.35, -.50 - .12 * np.sin(np.pi * h) - .22 * h; m = on > ar; x = (-4.2 + on * (1 - k) + ar * k)[m]; DX, DY, DZ, DK = np.r_[DX, x], np.r_[DY, 0 * x], np.r_[DZ, (yan * 1.75 * h)[m]], np.r_[DK, 0 * x + 1]

# ---- hareket: anahtarlar arasi donuslu egri
def tam(ks): t = np.array([k[0] for k in ks]); v = np.array([k[1] for k in ks], float); return CubicSpline(np.r_[t, T], np.vstack([v, v[:1]]), bc_type="periodic")
YOL = tam([(0, (-.5, -7.0, 0, -6.1, 15.0)), (.95, (-.2, -5.5, 0, -3.9, 14.6)), (CIK, (0, -3.5, 0, -1.2, 14.2)), (2.35, (.15, .9, 0, 1.5, 13.8)), (3.2, (.25, 3.1, 0, 2.6, 13.4)), (3.75, (.2, 3.0, 0, 2.5, 13.4)), (4.35, (-.05, 1.7, 0, 1.7, 13.6)), (DROP, (-.35, -.3, 0, .7, 14.6)),
    (5.7, (-.35, -2.4, 0, -1.3, 14.8)), (7.0, (0, -5.0, 0, -4.4, 14.4)), (8.6, (0, -7.3, .3, -6.9, 14.6)), (10.2, (.1, -8.4, .6, -8.0, 15.0)), (11.7, (-.2, -8.2, .2, -7.7, 15.2))])
def yon(h, u): h = np.array(h, float); h /= np.linalg.norm(h); u = np.array(u, float); u -= h * (u @ h); u /= np.linalg.norm(u); return np.array([h, u, np.cross(h, u)]).T
def dort(M):
    K = np.array([[M[0, 0] - M[1, 1] - M[2, 2], M[1, 0] + M[0, 1], M[2, 0] + M[0, 2], M[2, 1] - M[1, 2]], [0, M[1, 1] - M[0, 0] - M[2, 2], M[2, 1] + M[1, 2], M[0, 2] - M[2, 0]], [0, 0, M[2, 2] - M[0, 0] - M[1, 1], M[1, 0] - M[0, 1]], [0, 0, 0, np.trace(M)]]); K = K + np.triu(K, 1).T; return np.linalg.eigh(K)[1][:, -1]
YK = [(0, (.52, .85, .10), (-.75, .45, .25)), (.95, (.42, .90, .05), (-.80, .35, -.35)), (CIK, (.30, .95, 0), (-.65, .2, -.7)), (2.45, (.16, .98, .05), (-.45, .05, -.9)), (3.3, (-.08, .99, .10), (-.45, .05, -.9)), (4.0, (-.50, .85, .15), (-.65, -.35, -.65)), (4.5, (-.82, .55, .15), (-.55, -.72, -.4)), (DROP, (-.98, .15, .1), (-.15, -.95, -.25)),
    (5.7, (-.95, -.28, .1), (-.1, .15, .98)), (6.7, (-.90, -.38, .2), (-.25, .85, .45)), (8.2, (-.78, -.12, .62), (0, .97, .2)), (9.5, (.05, -.12, .99), (.1, .98, .1)), (10.6, (.82, -.05, .57), (.1, .98, .1)), (11.8, (.93, .32, .15), (-.30, .92, .25))]
_t, _q = [], []
for d in (-1, 0, 1):
    for t0, h0, u0 in YK: q = dort(yon(h0, u0)); _q.append(q if not _q or q @ _q[-1] > 0 else -q); _t.append(t0 + d * T)
DON = PchipInterpolator(_t, np.array(_q))
def matris(t): x, y, z, w = (lambda q: q / np.linalg.norm(q))(DON(t)); return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
def poz(x, y, z, k, t):
    """Yuzgecler gövdeye takilir, kuyruk dalgasi eklenir, dunyaya tasinir."""
    x, y, z = x.copy(), y.copy(), z.copy(); hava = ease(t, CIK, 2.4) * (1 - ease(t, 4.2, 5.4)); guc = .85 - .55 * hava
    m = k == 1
    if m.any(): e = .55 * guc * np.cos(np.pi * t / BAR - 3.6); q = x[m] + 4.2; x[m], y[m] = -4.2 + q * np.cos(e) , q * np.sin(-e) + .05 * np.abs(z[m]) ** 2
    y = swim(x, y, t, guc)
    for kod, yan in ((2, 1), (3, -1)):
        m = k == kod
        if m.any():
            ac = np.radians(-28 + 44 * hava + 15 * np.sin(2 * np.pi * t / (2 * BAR) + .5)); zz = np.abs(z[m]); yy = -.05 * zz ** 2; x[m] += 1.75 - .30 * zz * (1 - hava); y[m], z[m] = -.38 + zz * np.sin(ac) + yy, yan * (.70 + zz * np.cos(ac))
    M = matris(t); o = YOL(t % T); return M[0, 0] * x + M[0, 1] * y + M[0, 2] * z + o[0], M[1, 0] * x + M[1, 1] * y + M[1, 2] * z + o[1], M[2, 0] * x + M[2, 1] * y + M[2, 2] * z + o[2]

F, CX, CY = 1400, 540, 640
class Kam:
    def __init__(s, t): o = YOL(t % T); sar = .16 * np.exp(-max(0, t - DROP) * 4) * (t >= DROP); s.y, s.d = o[3] + sar * np.sin(t * 70), o[4] - .5 * np.exp(-max(0, t - DROP) * 1.6) * (t >= DROP); s.x = sar * np.cos(t * 53)
    def __call__(s, x, y, z): d = np.maximum(s.d - z, .3); return CX + (x - s.x) * F / d, CY - (y - s.y) * F / d, d
def serp(buf, X, Y, c, g, d=None, zb=None):
    ix, iy = np.floor(X).astype(np.int64), np.floor(Y).astype(np.int64); m = (ix >= 0) & (ix < W) & (iy >= 0) & (iy < H) & (g > .002)
    ix, iy, g = ix[m], iy[m], g[m]; c = c[m]
    if zb is not None: g = g * np.where(d[m] < zb[iy // ZR, ix // ZR] + .17, 1, .07)
    j = iy * W + ix
    for k in range(3): buf[..., k] += np.bincount(j, c[:, k] * g, H * W).reshape(H, W)
ZR = 5
def bul(a, r, o):
    k = max(1., float(a.max())); q = Image.fromarray((np.clip(a / k, 0, 1) ** .5 * 255).astype(np.uint8))
    if o > 1: q = q.resize((W // o, H // o), Image.BOX)
    q = q.filter(ImageFilter.GaussianBlur(r / o))
    if o > 1: q = q.resize((W, H), Image.BICUBIC)
    return (np.asarray(q).astype(np.float32) / 255) ** 2 * k
YY, XX = np.mgrid[0:H, 0:W].astype(np.float32)

# ---- deniz yuzeyi telleri, yildizlar, bulutsu
_zt = 7 - 34 * np.linspace(0, 1, 74) ** 1.7; _xt = np.linspace(-1, 1, 1500); SX = (_xt[None] * (14 - _zt[:, None]) * .47).ravel(); SZ = np.repeat(_zt, 1500); SD = np.hypot(SX + .3, SZ)
_x2 = np.repeat(np.linspace(-14, 14, 57), 900); _z2 = np.tile(7 - 30 * np.linspace(0, 1, 900) ** 1.5, 57); SX = np.r_[SX, _x2]; SZ = np.r_[SZ, _z2]; SD = np.hypot(SX + .3, SZ); SW = np.r_[np.full(74 * 1500, 1.), np.full(57 * 900, .55)]
def deniz(t):
    w = 6.2832 * t / T; y = .10 * np.sin(1.1 * SX + .6 * SZ - 5 * w) + .07 * np.sin(-.7 * SX + 1.3 * SZ + 4 * w) + .05 * np.sin(2.3 * SX - .8 * SZ - 7 * w)
    for t0, g in ((CIK, .30), (DROP, .95)):
        if t > t0: y = y + g * ripple(SD, t - t0) * ease(t, t0, t0 + .15)
    return y * (1 + 0 * SD)
N1 = 15000; YX, YZ = R.uniform(-13, 13, N1), R.uniform(-16, 8, N1); YV = R.uniform(-17, -.2, N1); YB = R.random(N1) ** 4; YR = np.array([[.5, .9, 1], [1, .5, .8], [.6, .5, 1], [1, .85, .6]])[R.integers(0, 4, N1)]; YF = R.integers(2, 7, N1); YD = np.hypot(np.hypot(YX, YZ), YV)
N2 = 2200; GX, GY, GB = R.uniform(0, W, N2), R.uniform(-300, 900, N2), R.random(N2) ** 5
HB = H + 420
def _bulut(o, r): q = np.asarray(Image.fromarray((R.random((HB // o, W // o)) * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(r)).resize((W, HB), Image.BICUBIC)).astype(np.float32); return (q - q.mean()) / q.std()
_a, _b, _c = _bulut(20, 5.5), _bulut(12, 2.6), _bulut(20, 7); _y = np.clip(.55 + .55 * _a + .22 * _b, 0, 1.9) ** 1.6; _r = np.clip(.5 + .42 * _c, 0, 1)[..., None]
BUL = (_y[..., None] * ((1 - _r) * np.array([.05, .42, .95]) + _r * np.array([.80, .10, .62]) + .22 * np.clip(_b, 0, 2)[..., None] * np.array([.45, .2, 1]))).astype(np.float32)
# ---- sicramalar
def damla(n, tohum, yaricap, hiz, yay): r = np.random.default_rng(tohum); a = 6.283 * r.random(n); u = r.random(n) ** .6; q = r.random(n); return r, a, yaricap * np.abs(r.normal(0, .55, n)), hiz * u * (.42 + .58 * (.5 + .5 * np.sin(9 * a + 2 * np.sin(4 * a))) ** 1.5) * (.55 + .45 * r.random(n)), yay * (.12 + .88 * q ** 1.3) * (.45 + .55 * u), r.random(n)
D1 = damla(26000, 4, .9, 6.0, 1.5); D2 = damla(130000, 5, 2.3, 12.5, 4.6); BB = np.sort(R.uniform(DROP + .5, T - 1.0, 90000)); BJ = R.normal(0, .10, (3, 90000)); BP = R.random(90000)

FONT = ImageFont.truetype("/usr/share/fonts/truetype/jetbrains-mono/JetBrainsMono-Regular.ttf", 28); CW = FONT.getlength("m")
KOD = open(__file__, encoding="utf-8").read().split("# --- on screen ---\n", 1)[1].split("\n# --- end ---", 1)[0].rstrip().split("\n"); TOP = np.cumsum([0] + [len(s) + 6 for s in KOD]); SAT = 8
BOYA = re.compile(r'(?P<y>""".*?"""|#.*)|(?P<k>\b(?:def|return|if|else|for|in)\b)|(?P<s>(?<!\w)\.?\d+\.?\d*)|(?P<f>\b\w+(?=\())|(?P<o>[^\s\w]+)|(?P<w>\w+)')
RENK = {"y": (140, 165, 200), "k": (255, 95, 170), "s": (255, 205, 115), "f": (90, 230, 255), "o": (160, 175, 205), "w": (235, 242, 250)}
def yazi(n):
    im = Image.new("RGB", (W, H)); d = ImageDraw.Draw(im); on = min(len(KOD) - 1, np.searchsorted(TOP, n, "right") - 1); kay = max(0, on - SAT + np.clip((n - TOP[on]) / (TOP[on + 1] - TOP[on]) * 2.5, 0, 1))
    for i in range(int(kay), on + 1):
        yy = 1340 + (i - kay) * 42; f = np.clip(1 - (kay - i) * 1.4, 0, 1); s = KOD[i][:max(0, int(n - TOP[i]))]; ton = lambda c: tuple(int(v * f) for v in c); d.text((60, yy), f"{i + 1:2d}", font=FONT, fill=ton((70, 95, 140)))
        for m in BOYA.finditer(s): d.text((60 + (3.2 + m.start()) * CW, yy), m.group(), font=FONT, fill=ton(RENK[m.lastgroup]))
        if i == on: x = 60 + (3.2 + len(s)) * CW + 2; d.rectangle((x, yy + 4, x + 14, yy + 34), fill=(90, 230, 255))
    return np.asarray(im).astype(np.float32) / 255

def kare(i):
    t = i / KARE * T; K = Kam(t); L = np.zeros((H, W, 3), np.float32); su = K.y < 0; yas = t - DROP; alt = ease(-K.y, -.6, 1.5)
    buyu = ease(t, DROP, DROP + .9) * (1 - ease(t, T - 2.6, T)); vur = np.exp(-max(0, yas) * 2.8) * (yas >= 0)
    # derinlik tamponu
    x, y, z = poz(DX, DY, DZ, DK, t); X, Y, d = K(x, y, z); ix, iy = (X / ZR).astype(int), (Y / ZR).astype(int); m = (ix >= 0) & (ix < W // ZR) & (iy >= 0) & (iy < H // ZR); zb = np.full(H // ZR * (W // ZR), 99.); np.minimum.at(zb, iy[m] * (W // ZR) + ix[m], d[m]); zb = zb.reshape(H // ZR, W // ZR)
    mas = np.asarray(Image.fromarray(((zb < 90) * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(3)).resize((W, H), Image.BILINEAR)).astype(np.float32) / 255
    # gokyuzu: ay ve yildizlar (yalniz su ustunde)
    gok = ease(K.y, -1.2, 1.2); ufuk = CY
    if gok > 0:
        my = 430 - (K.y - 2.6) * 70; r = np.hypot(XX - 560, YY - my); ic = np.clip((345 - r) / 2 + .5, 0, 1); yk = np.sqrt(np.clip(1 - (r / 345) ** 2, 0, 1)); cz = np.exp(-(np.sin((YY - my) / 345 * 24 + 1.6 * np.sin((XX - 560) / 120) * yk) / .22) ** 2)
        ay = (ic * (.05 + .20 * cz * (.35 + .65 * (YY - my + 345) / 690)) + 1.25 * np.exp(-((r - 345) / 2.6) ** 2)) * np.clip((ufuk - YY) / 4, 0, 1) * gok; L += (ay * (1 - .93 * mas))[..., None] * (np.array([1, .42, .62]) * (1 - np.clip((YY - my + 345) / 690, 0, 1))[..., None] + np.array([1, .68, .28]) * np.clip((YY - my + 345) / 690, 0, 1)[..., None]).astype(np.float32)
        gy = GY - (K.y - 2.6) * 45; g = (.12 + 1.6 * GB) * gok * (gy < ufuk - 6); g = g * (np.hypot(GX - 560, gy - my) > 350); jj = np.clip(gy.astype(int), 0, H - 1), GX.astype(int); serp(L, GX, gy, np.tile([.75, .85, 1.], (N2, 1)), g * (1 - mas[jj]))
    # yuzey
    ys = deniz(t); X, Y, d = K(SX, ys, SZ); ce = np.exp(-d / 17); on = np.exp(-((SD - 9.5 * yas) / 1.6) ** 2) * (yas > 0) * np.exp(-max(0, yas) * .8); ay2 = np.exp(-((SX - .1) / (1.0 + .12 * np.abs(SZ - 7))) ** 2) * gok
    g = SW * (.34 * ce * (1 + 1.4 * np.clip(ys * 4, -.6, 2)) + 1.6 * on + .55 * ay2 * np.clip(.4 + 6 * ys, 0, 2) * ce) * (1 - .45 * alt); c = karis(np.array([.05, .50, 1]), PEMBE, np.clip(on * .9 + .25 * np.sin(SX * .4 + SZ * .3), 0, 1)); c = karis(c, ALTIN, ay2 * .8); serp(L, X, Y, c, g * (d > 1.5), d, zb)
    # su alti: isik huzmeleri, yildiz tozu, bulutsu
    if alt > 0:
        yus = CY + K.y * F / K.d
        for q in range(7): xm = 540 + 190 * (q - 3) + 60 * np.sin(6.283 * t / T * (1 + q % 3) + q * 2) + (YY - yus) * (.10 * (q - 3)); L += (np.exp(-((XX - xm) / (30 + .10 * np.clip(YY - yus, 0, None))) ** 2) * np.exp(-np.clip(YY - yus, 0, None) / 620) * (YY > yus) * .085 * alt * (1 - .8 * mas))[..., None] * np.array([.15, .65, 1], np.float32)
        if buyu > 0: ky = int(np.clip(-K.y * 45, 0, 419)); L += BUL[ky:ky + H] * ((buyu * alt * .17) * (1 - .85 * mas) * np.exp(-((YY - 640) / 640) ** 2))[..., None]
        X, Y, d = K(YX, YV, YZ); cep = 1 if yas <= 0 else 1 + 9 * np.exp(-((YD - 7.5 * yas) / 1.3) ** 2); parl = (.10 + 1.5 * YB) * (.65 + .35 * np.sin(6.283 * YF * t / T + 9 * YB)) * (1 + 1.9 * buyu) * cep * alt; bb = d < 40
        for ox, oy, k in ((0, 0, 1), (1, 0, .6), (0, 1, .6), (1, 1, .4)): serp(L, X[bb] + ox, Y[bb] + oy, YR[bb], (parl * k)[bb] * .8, d[bb], zb)
        # kabarcik agi
        m = BB < t
        if m.any(): bx, by, bz = bubble_net(BB[m], t); ya = t - BB[m]; gen = 1 + .10 * ya; X, Y, d = K(bx * gen + BJ[0][m] * (1 + ya), -11.4 + by + BJ[1][m] * (1 + ya), bz * gen + BJ[2][m] * (1 + ya)); g = 1.7 * (.35 + 1.3 * BP[m] ** 4) * np.exp(-ya / 2.4) * ease(ya, 0, .2) * (1 - ease(t, T - 1.7, T - .05)) * 1.25; serp(L, X, Y, karis(BUZ, karis(MOR, PEMBE, .5 + .5 * np.sin(BB[m] * 1.9)), ya / 1.6), g, d, zb)
    # balina
    x, y, z = poz(BX, BY, BZ, BK, t); X, Y, d = K(x, y, z); dal = np.exp(-((((4.2 - BX) / 8.4 - t / (2 * BAR)) % 1 - .5) / .09) ** 2)
    sicak = np.clip(buyu * .9 * (.5 + .5 * np.sin(1.2 * BX + 6.283 * t / (4 * BAR))), 0, 1); c = karis(BC, karis(PEMBE, ALTIN, .5 + .5 * np.sin(BX * .8)), sicak * .55 * (BK != 1)); g = BG * (.62 + 1.0 * dal + .8 * vur) * (15 / d) ** 1.5; g = g * np.where((y < 0) & (K.y > .3), .35, 1); serp(L, X, Y, c, g * .62, d, zb)
    # sicramalar
    for (r, a, rr, v, vy, p), t0, xo, bek in ((D1, CIK, .05, 2.2), (D2, DROP, -.4, 3.4)):
        ya = t - t0
        if 0 <= ya < bek: yk = fall_back(v, ya); rad = rr + vy * ya * (.6 + .4 * p); el = 1.7 if t0 == DROP else 1; dx, dz = xo + rad * np.cos(a) * el, rad * np.sin(a); m = yk > -.05; X, Y, d = K(dx, yk, dz); g = (.35 + 1.8 * p ** 5) * (1 - ya / bek) ** 1.2 * m * ease(ya, -.02, .12) * (1.35 if t0 == DROP else .9); serp(L, X, Y, karis(np.tile(BUZ, (len(a), 1)), karis(CYAN, PEMBE, (np.sin(a * 2) + 1) / 2), np.clip(ya * 1.1, 0, .9)), g, d, zb)
    # govdeden suzulen su
    if CIK < t < DROP: rg = np.random.default_rng(77); j = rg.integers(0, len(DX), 24000); ge = rg.random(24000) * 1.1; t2 = np.maximum(t - ge, CIK); x, y, z = poz(DX[j], DY[j], DZ[j], DK[j], round(float(t), 4)); yy = y - .5 * 5.2 * ge ** 2 * .8; X, Y, d = K(x + .12 * ge * rg.normal(0, 1, 24000), yy, z); g = (.10 + .9 * rg.random(24000) ** 6) * (1 - ge / 1.1) * (yy > 0) * ease(t, CIK, CIK + .4) * (1 - .5 * ease(t, 3.4, 4.6)); serp(L, X, Y, np.tile(BUZ, (24000, 1)), g, d, zb)
    a = np.zeros((H, W, 3), np.float32) + np.array([.002, .006, .018], np.float32) * (1 + alt)
    for c in range(3): k = L[..., c]; a[..., c] += .95 * k + .50 * bul(k, 1.5, 1) + .42 * bul(k, 11, 4) + .55 * bul(k, 46, 8)
    a = 1 - np.exp(-1.5 * a); X, Y, d = K(np.array(-.3), np.array(0.), np.array(0.)); a += vur ** 2 * .42 * np.exp(-((XX - X) ** 2 + (YY - Y) ** 2 * 1.6) / 560 ** 2)[..., None] * np.array([.45, .85, 1], np.float32)
    n = TOP[-1] * np.clip((t + .35) / (T - .15), 0, 1); kod = yazi(n) * (1 - ease(t, T - .22, T - .02)) if t < T - .02 else 0 * a
    pan = np.clip((YY - 1270) / 80, 0, 1) * np.clip((1770 - YY) / 90, 0, 1); a = a * (1 - .80 * pan[..., None]); a = np.where(kod.max(2, keepdims=True) > 0, np.maximum(a * .35, kod), a)
    a = a * (1 - .28 * (((XX - 540) / 800) ** 2 + ((YY - 800) / 1300) ** 2))[..., None] + np.random.default_rng(i).normal(0, .006, (H, W, 1)); return (np.clip(a, 0, 1) * 255).astype(np.uint8).tobytes()

if __name__ == "__main__":
    cikti = sys.argv[1]
    if cikti.endswith(".png"): Image.frombytes("RGB", (W, H), kare(int(float(sys.argv[2]) / T * KARE))).save(cikti); sys.exit()
    ff = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-crf", "18", "-preset", "veryfast",
        "-maxrate", "22M", "-bufsize", "40M", "-pix_fmt", "yuv420p", "-movflags", "+faststart", cikti], stdin=subprocess.PIPE)
    with Pool(4) as p:
        for b in p.imap(kare, range(KARE), chunksize=4): ff.stdin.write(b)
    ff.stdin.close(); sys.exit(ff.wait())
