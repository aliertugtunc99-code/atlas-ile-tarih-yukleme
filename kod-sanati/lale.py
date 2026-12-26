"""Neon Osmanli lalesi: 15 sn dikey video. Kullanim: python3 lale.py cikti.mp4
Tek kare onizleme: python3 lale.py kare.png 9.5"""
import re, subprocess, sys, wave
from multiprocessing import Pool
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

W, H, OLCEK = 360, 640, 3      # piksel sanati izgarasi -> 1080x1920
FPS, SURE = 30, 15.0
CX, TABAN, PANEL = 180, 408, 414
RNG = np.random.default_rng(1718)   # Lale Devri'nin baslangici

# --- ekranda akan bolum basi ---
def yumusak(t, a, b):
    x = np.clip((t - a) / (b - a), 0, 1)
    return x * x * (3 - 2 * x)

def sap(t):
    boy = yumusak(t, -0.6, 3.8)
    u = np.linspace(0, boy, 700)[:, None]
    v = np.linspace(-1, 1, 14)[None, :]
    x = 9 * np.sin(u * 3.1 + 0.25 * np.sin(t)) * u
    y = -178 * u
    isik = 0.45 + 0.55 * np.sqrt(1 - v * v * 0.96)
    renk = isik[..., None] * [0.25, 1.0, 0.55]
    return x + v * 2.6, y + 0 * v, -v * v, renk

def yaprak(t, yon, boy, kavis, bas):
    acilma = yumusak(t, bas, bas + 3.2)
    u = np.linspace(0, 1, 500)[:, None]
    v = np.linspace(-1, 1, 60)[None, :]
    en = 13 * np.sin(np.pi * u ** 0.7) ** 0.9
    x = yon * (kavis * u ** 1.7 + v * en * 0.8)
    y = -boy * u * (1 - 0.12 * u * u) + v * en * 0.35
    damar = 0.55 + 0.25 * np.cos(v * 16)
    kenar = np.abs(v) ** 6
    renk = (damar + kenar)[..., None] * [0.12, 0.8, 0.5]
    return x * acilma, y * acilma, 3 + 0 * x, renk

def tac_yaprak(t, k):
    """Badem govde, hancer uc: Istanbul lalesi."""
    tomurcuk = yumusak(t, 3.0, 5.4)
    acik = yumusak(t, 5.0 + 0.12 * k, 11.5)
    u = np.linspace(0, 1, 620)[:, None]
    v = np.linspace(-1, 1, 170)[None, :]
    govde = np.sin(np.pi * u ** 0.62)
    en = 40 * govde ** 0.9 + 2 * (1 - u)
    r = (11 + 25 * acik) * govde + 66 * acik * u ** 3.2
    r = r - 11 * govde * v * v + 2.5 * (k % 2)
    aci = k * np.pi / 3 + 0.35 + 0.16 * (t - 7)
    yan = v * en * (0.55 + 0.45 * acik)
    x = r * np.cos(aci) - yan * np.sin(aci)
    z = r * np.sin(aci) + yan * np.cos(aci)
    y = -172 * u * (1 - 0.10 * acik * u) - 0.22 * z
    damar = 0.10 * np.cos(v * 26 + 5 * u)
    kenar = np.abs(v) ** 9 + 0.7 * u ** 7
    isik = 0.50 + 0.30 * u + damar + 0.006 * z
    renk = isik[..., None] * [1.0, 0.16, 0.50]
    renk = renk + kenar[..., None] * [0.55, 0.50, 0.55]
    alev = np.exp(-(v * 3.2) ** 2 - (u * 2.6) ** 2)
    renk = renk + alev[..., None] * [0.65, 0.50, 0.0]
    return x * tomurcuk, y * tomurcuk, z, renk

def ciz(t):
    tuval = np.zeros((H, W, 3))
    parcalar = [sap(t)]
    parcalar += [yaprak(t, -1, 150, 74, 0.9)]
    parcalar += [yaprak(t, 1, 122, 88, 1.7)]
    boy = yumusak(t, -0.6, 3.8)
    tepe = 9 * np.sin(boy * 3.1 + 0.25 * np.sin(t)) * boy
    for k in range(6):
        x, y, z, renk = tac_yaprak(t, k)
        x, y = x + tepe, y - 176 * boy
        parcalar.append((x, y, z, renk))
    for x, y, z, renk in sirala(parcalar):
        tuval[y, x] = renk          # uzaktan yakina
    return isilti(tuval, t)
# --- ekranda akan bolum sonu ---

def sirala(parcalar):
    X, Y, Z, R = [], [], [], []
    for i, (x, y, z, r) in enumerate(parcalar):
        x, y, z = np.broadcast_arrays(x, y, z)
        X.append(x.ravel()); Y.append(y.ravel()); R.append(np.broadcast_to(r, x.shape + (3,)).reshape(-1, 3))
        Z.append(z.ravel() - (1000 if i < 3 else 0))   # sap ve yapraklar cicegin arkasinda
    X = np.round(np.concatenate(X) + CX).astype(int); Y = np.round(np.concatenate(Y) + TABAN).astype(int)
    Z = np.concatenate(Z); R = np.concatenate(R)
    ok = (X >= 0) & (X < W) & (Y >= 0) & (Y < H)
    X, Y, Z, R = X[ok], Y[ok], Z[ok], R[ok]
    s = np.argsort(Z, kind="stable")
    yield X[s], Y[s], Z[s], R[s]

def bulanik(a, r):
    im = Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8))
    return np.asarray(im.filter(ImageFilter.GaussianBlur(r))).astype(float) / 255

def _doku(n):
    g = np.pad(RNG.random((n, n)), 2, mode="wrap"); p = 512 // n   # kenarlari dikissiz
    im = Image.fromarray((g * 255).astype(np.uint8)).resize((512 + 4 * p,) * 2, Image.BICUBIC)
    return np.asarray(im)[2 * p:2 * p + 512, 2 * p:2 * p + 512] / 255.0
DOKU = [_doku(n) for n in (8, 16, 32)]
YY, XX = np.mgrid[0:H, 0:W]
YILDIZ = [(RNG.integers(4, W - 4), RNG.integers(4, PANEL - 6), RNG.random() * 6.3, RNG.random()) for _ in range(95)]
TOZ = RNG.random((130, 5))

def isilti(tuval, t):
    maske = (tuval.sum(2) > 0).astype(float)
    m3 = np.repeat(maske[..., None], 3, 2)
    # arka plan + yildizlar
    a = np.zeros((H, W, 3)) + [0.018, 0.010, 0.040]
    for x, y, f, b in YILDIZ:
        p = (0.25 + 0.75 * b) * (0.55 + 0.45 * np.sin(t * (1 + 2 * b) + f))
        a[y, x] += p
        if b > 0.8:
            for d in (1, 2, 3):
                for dx, dy in ((d, 0), (-d, 0), (0, d), (0, -d)):
                    a[y + dy, x + dx] += p * 0.45 / d * np.array([1, .75, 1])
    # alevli hale: yukari akan gurultu
    n = sum(w * d[(YY + int(t * h)) % 512, (XX + int(9 * np.sin(t * .5 + i))) % 512]
            for i, (d, w, h) in enumerate(zip(DOKU, (.5, .32, .18), (26, 44, 70))))
    hale = bulanik(np.roll(m3, -14, 0), 30)[..., 0] ** .5
    alev = np.clip(hale * 2.6 - 1.2 * n - .25, 0, 1) * np.clip((n - .3) * 2.6, 0, 1)
    alev = np.floor(alev * 14) / 14                      # piksel sanati basamaklari
    ust = np.clip((330 - YY) / 160, 0, 1)[..., None]
    a += alev[..., None] * (ust * [0.95, 0.16, 0.62] + (1 - ust) * [0.08, 0.5, 0.42]) * 0.75
    a = np.where(maske[..., None] > 0, tuval, a)
    # tohum parlamasi (ilk saniyeler) ve acilis nabzi
    tohum = np.exp(-t * .55) * np.exp(-((XX - CX) ** 2 + (YY - TABAN + 5) ** 2) / (2 * (9 + 9 * t) ** 2))
    a += tohum[..., None] * [1.0, .55, .9]
    # yukselen polen
    guc = yumusak(t, 5.5, 9)
    for x0, faz, hiz, sal, b in TOZ:
        yas = (faz + t * (.07 + .11 * hiz)) % 1
        x = int(CX + (x0 - .5) * (70 + 210 * yas) + 8 * np.sin(t * 1.3 + sal * 6)); y = int(250 - 235 * yas)
        if 0 <= x < W and 0 <= y < H:
            a[y, x] += guc * np.sin(np.pi * yas) * (.4 + b) * np.array([1, .72, .55])
    c = np.clip(a, 0, 1)
    a = a + .50 * bulanik(c, 2.5) + .55 * bulanik(c * c, 11)
    return np.clip(a, 0, 1) ** .92

FONT = ImageFont.truetype("/usr/share/fonts/truetype/jetbrains-mono/JetBrainsMono-Regular.ttf", 27)
KAYNAK = open(__file__, encoding="utf-8").read()
KOD = KAYNAK.split("bolum basi ---\n", 1)[1].split("# --- ekranda akan bolum sonu", 1)[0].rstrip()
BOYA = re.compile(r'(?P<y>""".*?"""|#.*)|(?P<k>\b(?:def|return|for|in|range)\b)|(?P<s>\b\d+\.?\d*\b)|(?P<f>\b\w+(?=\())')
RENK = {"y": (120, 125, 150), "k": (255, 110, 190), "s": (255, 200, 130), "f": (130, 225, 255)}

def panel(im, t, kod=KOD, ad="lale.py", sure=SURE, gorunur=15):
    y0, satir_h = PANEL * OLCEK, 36
    ust = Image.new("RGBA", im.size, (0, 0, 0, 0)); d = ImageDraw.Draw(ust)
    d.rectangle((0, y0, 1080, 1920), fill=(5, 4, 12, 225))
    d.line((0, y0, 1080, y0), fill=(255, 90, 175, 150), width=2)
    d.text((44, y0 + 18), ad, font=FONT, fill=(255, 140, 205, 255))
    n = int(len(kod) * min(1, (t + .5) / (sure - .6)))
    satirlar = kod[:n].split("\n"); bas = max(0, len(satirlar) - gorunur); cw = FONT.getlength("m")
    for i, s in enumerate(satirlar[bas:]):
        y = y0 + 66 + i * satir_h
        d.text((44, y), f"{bas + i + 1:3d}", font=FONT, fill=(80, 78, 110, 255))
        d.text((44 + 5 * cw, y), s, font=FONT, fill=(222, 222, 238, 255))
        for m in BOYA.finditer(s):
            x = 44 + (5 + m.start()) * cw; w = len(m.group()) * cw
            d.rectangle((x, y, x + w, y + satir_h - 1), fill=(5, 4, 12, 255))
            d.text((x, y), m.group(), font=FONT, fill=RENK[m.lastgroup] + (255,))
        if i == len(satirlar) - bas - 1 and int(t * 4) % 2 == 0:
            x = 44 + (5 + len(s)) * cw; d.rectangle((x + 2, y + 4, x + 16, y + 32), fill=(255, 140, 205, 255))
    return Image.alpha_composite(im.convert("RGBA"), ust).convert("RGB")

def kare(i):
    t = i / FPS
    im = Image.fromarray((ciz(t) * 255).astype(np.uint8)).resize((1080, 1920), Image.NEAREST)
    return panel(im, t).tobytes()

def muzik(yol):
    """Ozgun beste: Re hicaz, ped + cinlama. Disaridan hicbir ses kullanilmaz."""
    sr = 44100; N = int(sr * SURE); t = np.arange(N) / sr; L = np.zeros(N); R = np.zeros(N)
    hz = lambda m: 440 * 2 ** ((m - 69) / 12)
    akor = [(38, 57, 62, 66), (39, 58, 63, 67), (43, 58, 62, 67), (38, 57, 62, 66, 69)]
    for j, notalar in enumerate(akor):
        bas = j * 3.75; zarf = np.clip((t - bas + .5) / 1.3, 0, 1) * np.clip((bas + 4.6 - t) / 1.3, 0, 1)
        for m in notalar:
            for det, sol in ((-.06, .8), (.06, .2)):
                f = hz(m + det); s = sum(np.sin(2 * np.pi * f * h * t + h) / h ** 2.1 for h in range(1, 6)) * zarf * .05
                L += s * sol; R += s * (1 - sol)
    ezgi = [(0, 74), (.94, 69), (1.41, 70), (1.875, 74), (2.8, 78), (3.75, 79), (4.69, 78), (5.16, 75), (5.625, 74), (6.56, 70),
            (7.5, 74), (7.97, 79), (8.44, 82), (9.375, 81), (10.3, 79), (11.25, 78), (11.72, 81), (12.19, 86)]
    for bas, m in ezgi:
        x = t - bas; e = (x > 0) * np.exp(-np.maximum(x, 0) * 2.1) * np.clip(x / .006, 0, 1); f = hz(m)
        s = (np.sin(2 * np.pi * f * x + 1.1 * np.exp(-np.maximum(x, 0) * 5) * np.sin(4 * np.pi * f * x))) * e * .15
        p = .35 + .3 * ((m * 7) % 5) / 4; L += s * (1 - p) * 1.4; R += s * p * 1.4
    r = np.random.default_rng(3); nr = int(sr * 2.6); k = np.exp(-np.arange(nr) / sr * 2.4); n2 = 1 << 20
    def yanki(s):
        ir = np.convolve(r.standard_normal(nr), np.ones(9) / 9, "same") * k; ir /= np.sqrt((ir ** 2).sum())
        return s + .42 * np.fft.irfft(np.fft.rfft(s, n2) * np.fft.rfft(ir, n2), n2)[:N]
    S = np.stack([yanki(L), yanki(R)], 1); S *= (np.clip(t / .05, 0, 1) * np.clip((SURE - t) / 1.2, 0, 1))[:, None]
    S = S / np.abs(S).max() * .8
    with wave.open(yol, "wb") as w:
        w.setnchannels(2); w.setsampwidth(2); w.setframerate(sr); w.writeframes((S * 32767).astype("<i2").tobytes())

if __name__ == "__main__":
    cikti = sys.argv[1]
    if cikti.endswith(".png"):
        Image.frombytes("RGB", (1080, 1920), kare(int(float(sys.argv[2]) * FPS))).save(cikti); sys.exit()
    ses = cikti + ".wav"; muzik(ses)
    ff = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1080x1920", "-r", str(FPS),
        "-i", "-", "-i", ses, "-c:v", "libx264", "-crf", "17", "-preset", "medium", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k",
        "-af", "loudnorm=I=-14:TP=-1.5", "-ar", "44100", "-t", str(SURE), "-movflags", "+faststart", cikti], stdin=subprocess.PIPE)
    with Pool() as p:
        for b in p.imap(kare, range(int(FPS * SURE)), chunksize=4): ff.stdin.write(b)
    ff.stdin.close(); sys.exit(ff.wait())
