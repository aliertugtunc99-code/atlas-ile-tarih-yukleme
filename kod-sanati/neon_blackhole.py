"""Neon Black Hole: galaksi ve kod yutulur, sessizlik, org basinda kara delik dogar, sonra yine galaksi. Isik yollari Schwarzschild denklemiyle.
13.17 sn = 95.7 BPM'de 7 olcu (3/4), dongu, 1080x1920, SESSIZ. Muzikteki bas girisi tam 5.64. saniyeye gelmeli.
python3 neon_blackhole.py cikti.mp4  |  python3 neon_blackhole.py kare.png 6.5"""
import re, subprocess, sys
from multiprocessing import Pool
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

W, H, FPS = 1080, 1920, 30
BAR = 1.881; T = 7 * BAR; DROP = 3 * BAR; JET = 4 * BAR; DON = 5 * BAR; KARE = round(T * FPS)
R = np.random.default_rng(1915)                       # genel gorelilik yili
def ease(t, a, b): x = np.clip((t - a) / (b - a), 0, 1); return x * x * (3 - 2 * x)

# --- on screen ---
def light_path(b, steps=950, da=.01):
    """Einstein bends the light. We follow."""
    u, v = 0 * b, 1 / b
    path = [u]
    for _ in range(steps):
        v = np.clip(v + (3 * u * u - u) * da, -9, 9)
        u = np.clip(u + v * da, -1, 1)
        path.append(u)
    return np.array(path)

def crossing(ex, ey, tilt):
    """Where does each ray hit the disk?"""
    c, s = np.cos(tilt), np.sin(tilt)
    phi = np.arctan2(c, -s * ey)
    x = np.sin(phi) * ex
    y = np.cos(phi) * s - np.sin(phi) * c * ey
    return phi, np.arctan2(y, x)

def orbit(r):
    """Closer means faster."""
    return 9.0 * r ** -1.5

def doppler(r, az, tilt):
    """One side races toward you."""
    v = np.sin(tilt) * np.cos(az) / np.sqrt(r)
    return (1 - .9 * v) ** -3

def fall(r, t):
    """Nothing comes back. Almost nothing."""
    x = np.clip(t, 0, 1)
    return r * (1 - x ** 1.7) ** .66, 2.6 * x ** 2
# --- end ---

# ---- isik tablosu: b (etki parametresi) x aci -> 1/r
NB, BMAX, DA = 7000, 42., .01
_b = (np.arange(NB) + .5) * BMAX / NB; U = light_path(_b).T.astype(np.float32)
_y = np.maximum.accumulate(U >= .5, 1); _k = np.maximum.accumulate((U <= 0) & (np.arange(U.shape[1]) > 5), 1) & ~_y
KAC = np.where(_k.any(1), _k.argmax(1) * DA, np.nan).astype(np.float32); U[_y] = 1; U[_k] = -1

# ---- disk dokusu: ince neon halkalar, her biri kendi parlaklik deseniyle doner
IC, DIS, TEL = 5.0, 24., 4.2; NT = int(DIS * TEL) + 2
def _yumusak(n, m, k): a = R.random((n, m)); f = np.fft.rfft(a, axis=1); f *= np.exp(-(np.arange(f.shape[1]) / k) ** 2); a = np.fft.irfft(f, m, axis=1); return (a - a.mean(1, keepdims=True)) / a.std(1, keepdims=True)
DOKU = np.clip(.75 + .45 * _yumusak(NT, 1024, 5) + .40 * _yumusak(NT, 1024, 26), .05, 2.6).astype(np.float32) * R.uniform(.45, 1.5, (NT, 1)).astype(np.float32)
YY, XX = np.mgrid[0:H, 0:W].astype(np.float32); CX, CY = 540, 640

# ---- yildizlar (yon haritasi): isik bukulmesiyle birlikte kayarlar
SG, SY = 2400, 1200; GOK = np.zeros((SY, SG, 3), np.float32)
_n = 5200; _sx, _sy, _sb = R.integers(1, SG - 2, _n), (np.arccos(R.uniform(-.98, .98, _n)) / np.pi * SY).astype(int), R.random(_n) ** 5
_sr = np.array([[1, .85, .95], [.6, .8, 1], [1, .5, .8], [.7, .55, 1]])[R.integers(0, 4, _n)]
for dx, dy, k in ((0, 0, 1), (1, 0, .5), (0, 1, .5), (-1, 0, .3), (0, -1, .3)): GOK[np.clip(_sy + dy, 0, SY - 1), _sx + dx] += _sr * ((.12 + 1.9 * _sb) * k)[:, None]

def delik(t):
    """Kara deligin kendisi: M piksel olcegi, disk, foton halkasi, bukulmus yildizlar."""
    M = 37 * (1 + .22 * np.exp(-(t - DROP) * 3.2)) * (1 - .10 * ease(t, JET, DON)) * (1 - ease(t, DON + .1, DON + 2.0)) + .02
    tilt = np.radians(86 - 7 * ease(t, DROP, DON) - 21 * ease(t, DON, DON + 2.0)); roll = np.radians(-24 + 10 * np.sin((t - DROP) * .55)); sar = 14 * np.exp(-(t - DROP) * 4)
    cx, cy = CX + sar * np.sin(t * 61), CY + sar * np.cos(t * 47); X, Y = (XX - cx) / M, -(YY - cy) / M; X, Y = X * np.cos(roll) - Y * np.sin(roll), X * np.sin(roll) + Y * np.cos(roll)
    b = np.hypot(X, Y); ex, ey = X / (b + 1e-6), Y / (b + 1e-6); ib = np.minimum((b / BMAX * NB).astype(np.int32), NB - 1); a = np.zeros((H, W, 3), np.float32); on = np.ones((H, W), np.float32)
    phi, az = crossing(ex, ey, tilt); guc = (1 - ease(t, DON + .5, DON + 1.7)); yan = 5 + (t - DROP) * 42                     # disk icten disa tutusur
    for sira in range(3):
        f = (phi + sira * np.pi) / DA; i = np.minimum(f.astype(np.int32), U.shape[1] - 2); w = f - i; u0, u1 = U[ib, i], U[ib, i + 1]; gec = (u0 > 0) & (u1 > 0) & (u1 < .5); u = u0 + (u1 - u0) * w; r = np.where(gec, 1 / np.maximum(u, 1e-3), 99)
        m = (r > IC) & (r < DIS) & (b < BMAX - 1); rr = r[m]; aa = az[m] + sira * np.pi
        if not len(rr): continue
        q = rr * TEL; k = q.astype(np.int32); fr = q - k; dn = (aa / 6.2832 - orbit(rr) * t / 6.2832 * .55) * 1024; j = np.floor(dn).astype(np.int32); jw = dn - j; tx = DOKU[k, j % 1024] * (1 - jw) + DOKU[k, (j + 1) % 1024] * jw
        cizgi = np.exp(-((fr - .5) / .17) ** 2); isik = (.16 + 1.35 * cizgi) * tx if sira == 0 else .62 * tx + .1
        z = ease(rr, IC, IC + 1.0) * (1 - ease(rr, DIS * .62, DIS)); d = doppler(rr, aa, tilt); on2 = np.exp(-((rr - yan) / 2.2) ** 2) * 3
        L = isik * z * (6.5 / rr) ** 1.25 * np.clip(d, .22, 4.2) ** .85 * (rr < yan) * (1.35 + on2) * guc
        s = np.clip((d - .55) / 1.6, 0, 1)[:, None]; h = np.clip((rr - IC) / 13, 0, 1)[:, None]
        c = (np.array([1, .62, .30]) * (1 - h) ** 3 + np.array([1, .06, .42]) * 3 * h * (1 - h) ** 2 + np.array([.75, .08, 1]) * 3 * h ** 2 * (1 - h) + np.array([.25, .15, 1]) * h ** 3) * (1 - s) + (np.array([.85, .95, 1]) * (1 - h) ** 3 + np.array([.10, .75, 1]) * 3 * h * (1 - h) ** 2 + np.array([.25, .30, 1]) * 3 * h ** 2 * (1 - h) + np.array([.55, .10, 1]) * h ** 3) * s
        a[m] += (c * (L * on[m])[:, None]).astype(np.float32); on[m] *= 1 - .75 * z * guc
    # foton halkasi + yildizlar
    a += (np.exp(-((b - 5.235) / (.045 + .4 / M)) ** 2) * on * (.9 + 1.5 * np.exp(-(t - DROP) * 2)) * guc)[..., None] * np.array([1, .80, .95], np.float32)
    fi = KAC[ib]; fi = np.where(b < BMAX - 1, fi, np.pi + 0 * b); ok = np.isfinite(fi); fi = np.where(ok, fi, 0); dx, dy, dz = np.sin(fi) * ex, np.sin(fi) * ey, np.cos(fi); sap = np.minimum(b * M / 1500, 1)
    # uzaktaki isinlar icin gercek yon: goz acisi + sapma
    dz2 = np.where(b < BMAX - 1, dz, -np.cos(sap)); tt = np.pi - np.arccos(np.clip(dz2, -1, 1)); goz = b * M / 1500; tt = goz - np.where(b < BMAX - 1, np.maximum(fi - np.pi, 0), 4 / np.maximum(b, 1)); vx, vy, vz = np.sin(tt) * ex, np.sin(tt) * ey, np.cos(tt)
    gx = ((np.arctan2(vx, vz) / 6.2832 + .5 + .004 * t) * SG).astype(np.int32) % SG; gy = np.clip((np.arccos(np.clip(vy, -1, 1)) / np.pi * SY).astype(np.int32), 0, SY - 1); a += GOK[gy, gx] * (on * ok * ease(t, DROP, DROP + .4) * (1 - ease(t, DON + .4, DON + 1.8)))[..., None] * .8
    golge = (~ok) & (b < 5.3); return a, golge, M, tilt, roll, cx, cy

# ---- galaksi
NG = 300000; g_r = 640 * R.random(NG) ** .72; kol = R.integers(0, 3, NG); cek = R.random(NG) < .13
g_a = kol * 2.0944 - 2.35 * np.log(np.maximum(g_r, 26) / 26) + R.normal(0, 1, NG) * (.13 + 20 / (g_r + 45)) * np.where(R.random(NG) < .25, 2.4, 1); g_r[cek] = np.abs(R.normal(0, 52, cek.sum())); g_a[cek] = R.random(cek.sum()) * 6.283
g_z = R.normal(0, 1, NG) * (5 + 34 * np.exp(-g_r / 55)); g_s, g_p = R.random(NG), R.random(NG); _h = np.clip(g_r / 640, 0, 1)[:, None]
g_c = np.array([1, .78, .42]) * (1 - _h) ** 5 + np.array([1, .10, .50]) * 5 * _h * (1 - _h) ** 3 + np.array([.62, .16, 1]) * 5 * _h ** 2 * (1 - _h) + np.array([.08, .62, 1]) * _h ** 1.5
g_c[g_p > .93] = g_c[g_p > .93] * .3 + np.array([1, .25, .6]) * .8; g_w = (.30 + 1.1 * g_p ** 7 * 2.4) * (1 - .35 * _h[:, 0]); JX, JY = R.uniform(-.5, .5, (2, NG))
def galaksi(t):
    if t < DROP: ts = .30 + 2.75 * (g_r / 640) ** .9 + .35 * g_s; q = (t - ts) / 1.35; r, da = fall(g_r, q); a = g_a + .25 * t + da * (1 + 60 / (g_r + 60)); w = g_w * (q < 1) * (1 + 1.2 * np.clip(q, 0, 1))
    else: e = ease(t, DON + .15 + .8 * g_s * .5 + .7 * g_r / 640, DON + 1.75 + .8 * g_s * .5 + .75 * g_r / 640); r = g_r * e; a = g_a + .25 * (t - T) - 3.2 * (1 - e) ** 1.5; w = g_w * np.clip(e * 6, 0, 1) * (.30 + .70 * e ** 1.5)
    eg = np.radians(56); ro = np.radians(-24); x, y = r * np.cos(a), r * np.sin(a); y = y * np.cos(eg) + g_z * np.clip(r / (g_r + 1), 0, 1) * np.sin(eg); return CX + x * np.cos(ro) + y * np.sin(ro), CY - (-x * np.sin(ro) + y * np.cos(ro)), w

def serp(buf, X, Y, c, g):
    ix, iy = np.floor(X).astype(int), np.floor(Y).astype(int); m = (ix >= 0) & (ix < W) & (iy >= 0) & (iy < H) & (g > .002); j = iy[m] * W + ix[m]
    for k in range(3): buf[..., k] += np.bincount(j, c[m, k] * g[m], H * W).reshape(H, W)
def bul(a, r, o):
    k = max(1., float(a.max())); q = Image.fromarray((np.clip(a / k, 0, 1) ** .5 * 255).astype(np.uint8))
    if o > 1: q = q.resize((W // o, H // o), Image.BOX)
    q = q.filter(ImageFilter.GaussianBlur(r / o))
    if o > 1: q = q.resize((W, H), Image.BICUBIC)
    return (np.asarray(q).astype(np.float32) / 255) ** 2 * k

# ---- kod paneli
FONT = ImageFont.truetype("/usr/share/fonts/truetype/jetbrains-mono/JetBrainsMono-Regular.ttf", 28); CW = FONT.getlength("m")
KOD = open(__file__, encoding="utf-8").read().split("# --- on screen ---\n", 1)[1].split("\n# --- end ---", 1)[0].rstrip().split("\n"); TOP = np.cumsum([0] + [len(s) + 6 for s in KOD]); SAT = 8
BOYA = re.compile(r'(?P<y>""".*?"""|#.*)|(?P<k>\b(?:def|return|if|else|for|in)\b)|(?P<s>(?<!\w)\.?\d+\.?\d*)|(?P<f>\b\w+(?=\())|(?P<o>[^\s\w]+)|(?P<w>\w+)')
RENK = {"y": (160, 155, 205), "k": (255, 90, 180), "s": (255, 200, 110), "f": (90, 225, 255), "o": (175, 168, 210), "w": (238, 236, 250)}
def yazi(n, imlec=True):
    im = Image.new("RGB", (W, H)); d = ImageDraw.Draw(im); on = min(len(KOD) - 1, np.searchsorted(TOP, n, "right") - 1); kay = max(0, on - SAT + np.clip((n - TOP[on]) / (TOP[on + 1] - TOP[on]) * 2.5, 0, 1))
    for i in range(int(kay), on + 1):
        yy = 1340 + (i - kay) * 42; f = np.clip(1 - (kay - i) * 1.4, 0, 1); s = KOD[i][:max(0, int(n - TOP[i]))]; ton = lambda c: tuple(int(v * f) for v in c); d.text((60, yy), f"{i + 1:2d}", font=FONT, fill=ton((95, 85, 145)))
        for m in BOYA.finditer(s): d.text((60 + (3.2 + m.start()) * CW, yy), m.group(), font=FONT, fill=ton(RENK[m.lastgroup]))
        if i == on: global IMLEC; IMLEC = (60 + (3.2 + len(s)) * CW + 2, yy + 4)
        if i == on and imlec: d.rectangle((IMLEC[0], IMLEC[1], IMLEC[0] + 14, IMLEC[1] + 30), fill=(255, 90, 180))
    return np.asarray(im).astype(np.float32) / 255
_p = yazi(TOP[-1], False); IML0 = IMLEC; HY, HX = np.nonzero(_p.max(2) > .03); HC = _p[HY, HX]; _hk = ((HY - 1340) // 42) * 100 + ((HX - 60) / CW).astype(int); _hr = R.random(5000)[_hk]
HB = .75 + .17 * ((HY - 1340) // 42) + 1.25 * _hr; HR, HA = np.hypot(HX - CX, HY - CY), np.arctan2(HY - CY, HX - CX); _mr = np.bincount(_hk, HR, 5000) / np.maximum(np.bincount(_hk, minlength=5000), 1); HB = HB + .010 * (HR - _mr[_hk])
def harfler(t):
    """Harfler tek tek kopar, uzayarak delige akar."""
    q = (t - HB) / 1.75; r, da = fall(HR, q); a = HA + da * .8; return CX + r * np.cos(a), CY + r * np.sin(a), (q < 1) & (r > 20), q

def kare(i):
    t = i / KARE * T; a = np.zeros((H, W, 3), np.float32); a += np.array([.005, .004, .016], np.float32); L = np.zeros((H, W, 3), np.float32); golge = None; kod = None; patla = np.exp(-max(0, t - DROP) * 2.6) * (t >= DROP)
    if t < DROP or t > DON: X, Y, w = galaksi(t); serp(L, X + JX, Y + JY, g_c, w * .62)
    if t < DROP:
        ro = 86 * ease(t, .15, 3.9) ** .8 * (1 - .55 * ease(t, 4.35, 5.2)) * (1 + .03 * np.sin(t * 40) * ease(t, 4.6, DROP)); mes = np.hypot(XX - CX, YY - CY)
        L *= np.clip((mes - ro) / 2 + .5, 0, 1)[..., None]; hal = (.35 + .8 * ease(t, .3, 3.5)) * (1 - .55 * ease(t, 4.3, 4.9)); L += (np.exp(-((mes - ro - 2) / 2.2) ** 2) * hal * (ro > 1) * 1.5)[..., None] * np.array([1, .55, .85], np.float32)
        # uzak yildizlar da ice kayar
        rg = np.random.default_rng(8); n = 900; sr, sa, sb = 1300 * rg.random(n) ** .5, rg.random(n) * 6.283, rg.random(n); q = (t - 1.6 - 1.6 * rg.random(n)) / 1.3; r, da = fall(sr, q); serp(L, CX + r * np.cos(sa + da), CY + r * np.sin(sa + da), np.tile([.8, .85, 1.], (n, 1)), (q < 1) * (r > ro) * (.25 + 2.2 * sb ** 5))
        HXt, HYt, ok, q = harfler(t); dur = q <= 0; kod = np.zeros((H, W, 3), np.float32); kod[HY[dur], HX[dur]] = HC[dur]; uc = ok & ~dur; [serp(L, HXt[uc] + ox, HYt[uc] + oy, HC[uc] ** 1.2, 1.5 + 1.6 * np.clip(q[uc], 0, 1)) for ox in (0, 1) for oy in (0, 1)]
        # en son imlec gider
        qi = np.clip((t - 4.75) / .75, 0, 1); x0, y0 = IML0
        if qi <= 0: kod[int(y0):int(y0) + 31, int(x0):int(x0) + 15] = np.array([1, .35, .7]) * (1 if t < 3.6 or int(t * 6) % 2 else .12)
        elif qi < 1:
            n = 5000; px, py = x0 + 14 * rg.random(n), y0 + 30 * rg.random(n); r0, a0 = np.hypot(px - CX, py - CY), np.arctan2(py - CY, px - CX); r, da = fall(r0, np.clip(qi * 1.18 - .0022 * (r0 - r0.min()) - .1 * rg.random(n), 0, 1)); serp(L, CX + r * np.cos(a0 + da * .8), CY + r * np.sin(a0 + da * .8), np.tile([1., .3, .7], (n, 1)), np.full(n, 1.) * (r > ro))
    else:
        if t < DON + 2.0: d, golge, M, tilt, roll, cx, cy = delik(t); L += d
        # jetler
        gj = ease(t, JET, JET + .25) * (1 - ease(t, DON, DON + .7))
        if gj > 0:
            rg = np.random.default_rng(3); n = 80000; s = rg.random(n); yon = np.where(rg.random(n) < .5, 1, -1); tel = rg.integers(0, 4, n); h = 60 + 1350 * s; ac = (t - JET) * 4200; ge = (5 + 78 * s ** .8) * np.where(rg.random(n) < .55, 1, rg.random(n)); fz = tel * 1.571 + 15 * s - t * 13; yan = ge * np.cos(fz) + rg.normal(0, 1.2, n); par = (.30 + 1.1 * np.exp(-((s * 3 - t * 3.2 + tel * .1) % 1 / .16) ** 2)) * (.55 + .45 * np.sin(fz)) * (1 - s) ** .7
            up = np.array([np.sin(-roll), np.cos(-roll)]) * -1; X = cx + yon * h * np.sin(tilt) * -np.sin(roll) * -1 * -1 + yan * np.cos(roll); Y = cy - yon * h * np.sin(tilt) * np.cos(roll) + yan * np.sin(roll) * 1
            X = cx + yon * h * np.sin(tilt) * np.sin(roll) + yan * np.cos(roll); serp(L, X, Y, np.where(s[:, None] < .35, [[.75, .92, 1.]], [[.18, .55, 1.]]) + np.outer(np.clip(s - .4, 0, 1), [.5, -.3, 0]), par * gj * 2.6 * (h < ac))
        for bas, g in ((DROP, 1.7), (JET, .5), (DON, .9)):
            yas = t - bas
            if 0 <= yas < 1.1: n = 26000; rg = np.random.default_rng(2); q = np.linspace(0, 6.283, n); rr = 200 + 1500 * yas ** .8 + rg.normal(0, 1.5 + 10 * yas, n); serp(L, CX + rr * np.cos(q), CY + rr * np.sin(q), np.tile([1., .55, .95], (n, 1)), np.full(n, g * (1 - yas / 1.1) ** 2))
        n = TOP[-1] * np.clip((t - DROP - .1) / (T - DROP - .45), 0, 1); kod = yazi(n) if n > 0 else None
    if golge is not None:
        L[golge] = 0
    for c in range(3): k = L[..., c]; a[..., c] += .95 * k + .50 * bul(k, 1.5, 1) + .42 * bul(k, 11, 4) + .55 * bul(k, 46, 8)
    if golge is not None: a[golge] *= .35
    a = 1 - np.exp(-1.5 * a); a += patla ** 2 * .30 * np.exp(-((XX - CX) ** 2 + (YY - CY) ** 2) / 620 ** 2)[..., None] * np.array([.95, .45, 1])
    if kod is not None:
        pk = 1 if t >= DROP else 1 - ease(t, 2.2, 3.6); pan = np.clip((YY - 1280) / 70, 0, 1) * np.clip((1760 - YY) / 90, 0, 1) * pk; a = a * (1 - .72 * pan[..., None]); a = np.where(kod.max(2, keepdims=True) > 0, np.maximum(a * .35, kod), a)
    a = a * (1 - .28 * (((XX - 540) / 800) ** 2 + ((YY - 800) / 1300) ** 2))[..., None] + np.random.default_rng(i).normal(0, .006, (H, W, 1)); return (np.clip(a, 0, 1) * 255).astype(np.uint8).tobytes()

if __name__ == "__main__":
    cikti = sys.argv[1]
    if cikti.endswith(".png"): Image.frombytes("RGB", (W, H), kare(int(float(sys.argv[2]) / T * KARE))).save(cikti); sys.exit()
    ff = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-crf", "18", "-preset", "veryfast",
        "-maxrate", "22M", "-bufsize", "40M", "-pix_fmt", "yuv420p", "-movflags", "+faststart", cikti], stdin=subprocess.PIPE)
    with Pool(4) as p:
        for b in p.imap(kare, range(KARE), chunksize=4): ff.stdin.write(b)
    ff.stdin.close(); sys.exit(ff.wait())
