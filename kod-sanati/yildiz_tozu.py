"""Fotograflari isikli nokta bulutuna cevirir: 16 sn, 1080x1920, 120 bpm.
python3 yildiz_tozu.py FOTO_KLASORU cikti.mp4  |  ... kare.png 4.2
Klasorde sahneler.json olmali: [{dosya, sure, odak:[x,y,rx,ry], kes:x, gok:0/1, arka:0-1}]"""
import json, os, subprocess, sys, wave
from multiprocessing import Pool
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps

W, H, FPS = 1080, 1920, 30
KL = sys.argv[1]; SAHNE = json.load(open(os.path.join(KL, "sahneler.json")))
BAS = np.cumsum([0] + [s["sure"] for s in SAHNE]); SURE = float(BAS[-1])
YAZI = "Fotoğraflarım\nyıldız tozuna\ndönüşüyor"
yum = lambda x: (lambda q: q * q * (3 - 2 * q))(np.clip(x, 0, 1))

def alan(r, n):
    """Yumusak gurultu vektor alani (curl: girdap gibi akar)."""
    g = np.asarray(Image.fromarray((r.random((n * 16 // 9 + 1, n)) * 255).astype(np.uint8)).resize((270, 480), Image.BICUBIC).filter(ImageFilter.GaussianBlur(6))) / 255.
    dy, dx = np.gradient(g); m = np.hypot(dx, dy).max(); return dy / m, -dx / m

def hazirla(k):
    s = SAHNE[k]; r = np.random.default_rng(100 + k)
    ham = ImageOps.exif_transpose(Image.open(os.path.join(KL, s["dosya"]))).convert("RGB")
    ol = max((W + 120) / ham.width, (H + 160) / ham.height); im = ham.resize((round(ham.width * ol), round(ham.height * ol)), Image.LANCZOS)
    a = np.asarray(im).astype(np.float32) / 255; ih, iw = a.shape[:2]
    x0 = np.clip(s["kes"] * iw - W / 2, 60, iw - W - 60); y0 = (ih - H) / 2                 # kadraj
    gx, gy = np.meshgrid(np.arange(x0 - 58, x0 + W + 58, 1.7), np.arange(0, ih - 1, 1.7))
    jj, ii_ = np.indices(gx.shape); esik = ((52.9829189 * ((.06711056 * ii_ + .00583715 * jj) % 1)) % 1).ravel()   # esit aralikli secim
    esik = np.clip(esik + r.uniform(-.09, .09, esik.shape), 0, 1)
    gx = (gx + r.uniform(-.55, .55, gx.shape)).ravel(); gy = (gy + r.uniform(-.55, .55, gy.shape)).ravel()
    c = a[np.clip(gy, 0, ih - 1).astype(int), np.clip(gx, 0, iw - 1).astype(int)]
    fx, fy, rx, ry = s["odak"]; d2 = ((gx / iw - fx) / rx) ** 2 + ((gy / ih - fy) / ry) ** 2
    konu = np.exp(-d2 ** 2 * .7); lum = c @ np.array([.3, .59, .11], np.float32)
    isik = (s["arka"] + (1 - s["arka"]) * konu) * s.get("parlak", 1)
    gok = np.zeros(len(gx), bool)
    if s["gok"]:                                                                              # patlak beyaz gok -> gece
        beyaz = np.asarray(im.convert("L").filter(ImageFilter.MinFilter(3))) > 226; ust = np.cumprod(beyaz, 0).astype(bool)
        gok = ust[np.clip(gy, 0, ih - 1).astype(int), np.clip(gx, 0, iw - 1).astype(int)]
    gri = np.asarray(im.convert("L").filter(ImageFilter.GaussianBlur(1.5))).astype(np.float32) / 255; ey, ex = np.gradient(gri)
    ken = np.asarray(Image.fromarray((np.clip(np.hypot(ex, ey) * 16, 0, 1) * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.2)))[np.clip(gy, 0, ih - 1).astype(int), np.clip(gx, 0, iw - 1).astype(int)] / 255.
    olas = .13 + .30 * konu + .10 * lum + .60 * ken * (.4 + .6 * konu)
    kal = np.where(gok, r.random(len(gx)) < .012, esik < olas)      # ayrinti sik, duz yuzey seyrek
    c = np.where(gok[:, None], np.array([.45, .6, 1.], np.float32) * r.random((len(gx), 1)) * .9, c)
    ort = c.mean(1, keepdims=True); c = np.clip(ort + (c - ort) * 1.22, 0, 1) ** (1.12 - .22 * konu[:, None]) * isik[:, None] * (.80 + .75 * r.random((len(gx), 1)) ** 2.5) * 1.06
    z = 130 * konu + 22 * (lum - .5) + r.normal(0, 2.5, len(gx))                                              # one cikan konu
    vx, vy = alan(r, 6); wx, wy = alan(r, 13); X, Y = gx - x0, gy - y0
    ii = np.clip(Y / 4, 0, 479).astype(int), np.clip(X / 4, 0, 269).astype(int)
    akis = np.stack([vx[ii] + .5 * wx[ii], vy[ii] + .5 * wy[ii]], 1)
    kacak = (r.random(len(gx)) < .035 + .20 * np.exp(-((konu - .40) / .22) ** 2)) & (lum > .16)                          # tozup giden noktalar
    f = lambda q: q[kal].astype(np.float32)
    kucuk = ham.copy(); kucuk.thumbnail((270, 360), Image.LANCZOS)
    return dict(X=f(X), Y=f(Y), Z=f(z), C=f(c), A=f(akis), R=f(r.random(len(gx))), Q=f(r.normal(size=(len(gx), 2))), K=kacak[kal], konu=f(konu), kucuk=kucuk,
                ren=np.clip(np.quantile(c[kal][lum[kal] > .35], .8, axis=0) * 1.3 + .12, 0, 1))

VERI = [None] * len(SAHNE)
r0 = np.random.default_rng(5); YIL = [(r0.random(700) * W, r0.random(700) * H, r0.random(700))][0]

def bulut(k, u, t):
    if VERI[k] is None: VERI[k] = hazirla(k)
    v = VERI[k]; s = SAHNE[k]["sure"]; son = k == len(SAHNE) - 1
    gir = np.clip((u + (.55 if k == 0 else .12)) / .95 - .35 * v["R"], 0, 1); dag = (1 - gir) ** 3   # 1 -> 0 toplanma
    cik = np.clip((u - (s - (1.1 if son else .32))) / (1.1 if son else .32), 0, 1) ** 2 * (.6 + .8 * v["R"])
    vur = np.exp(-((t % .5) / .11)) * .9
    dal = np.sin(v["Y"] * .008 + t * 2.1 + v["X"] * .004) * (2 + 6 * (1 - v["konu"]))                                             # yuz neredeyse sabit
    gx = v["X"] + dal + (v["A"][:, 0] * 520 + v["Q"][:, 0] * 90) * (dag + cik); gy = v["Y"] + dal * .5 + (v["A"][:, 1] * 520 + v["Q"][:, 1] * 90) * (dag + cik) - 140 * cik
    yas = (v["R"] * 7.3 + t * .55) % 1; kk = v["K"]
    gx = np.where(kk, gx + (v["A"][:, 0] * 420 + 110) * yas ** 1.4, gx); gy = np.where(kk, gy + (v["A"][:, 1] * 420 - 120) * yas ** 1.4, gy)
    yaw = .34 * np.sin((u / s - .5) * 2.2) * (1 if k % 2 else -1); buyu = 1.0 + .05 * u / s + .006 * vur
    z = v["Z"] * (1 + .10 * vur); p = 1100 / (1100 - z)
    x = W / 2 + (gx - W / 2 + z * yaw * 1.6) * p * buyu; y = H / 2 + (gy - H / 2) * p * buyu
    par = (1 - .45 * np.clip(dag, 0, 1)) * (1 - np.clip(cik, 0, 1) * .85) * np.where(kk, 1.7 * np.sin(np.pi * yas) + .15, 1)
    return x, y, v["C"] * (par * (.98 + .14 * vur))[:, None]

TOZ = np.random.default_rng(77); TQ, TG, TB = TOZ.random((9, 9000)), TOZ.normal(size=(9, 9000)), TOZ.random((9, 9000)) ** 3
def seritler(k, u, t, ren):
    """Kadrajda dolanan toz akintilari: ince ipler + dagilan taneler."""
    X, Y, C = [], [], []; s = SAHNE[k]["sure"]
    for j in range(9):
        f = j * 1.7 + k * 2.3; yon = 1 if (j + k) % 2 else -1; q = (TQ[j] + t * .05) % 1
        orta = H * (.04 + .115 * j) + 190 * np.sin(q * 4.2 + f + t * .6) + 80 * np.sin(q * 9.5 - t * .9 + f)
        ip = np.round(TG[j] * 1.6) * 11 * np.sin(q * 5 + t * .8 + f); sac = TG[j] * (3 + 46 * TB[j])
        bas = (u / s * 1.2 + j * .23) % 1.5 - .25; par = np.exp(-((q - bas) / .34) ** 2) * (.22 + 1.1 * TB[j])
        X.append((q if yon > 0 else 1 - q) * 1280 - 100 + sac * .5); Y.append(orta + ip + sac); C.append(par[:, None] * (ren * (.8 + .3 * (j % 2)) + .12))
    return np.concatenate(X), np.concatenate(Y), np.concatenate(C)

def yaz(c, x, y, kalin):
    ix, iy = x.astype(np.int32), y.astype(np.int32); top = np.zeros((H * W, 3), np.float32); say = np.zeros(H * W, np.float32)
    for dx, dy, w in ((0, 0, 1.), (1, 0, .85), (0, 1, .85), (1, 1, .7)) if kalin else ((0, 0, 1.),):
        a, b = ix + dx, iy + dy; m = (a >= 0) & (a < W) & (b >= 0) & (b < H); idx = b[m] * W + a[m]
        for q in range(3): top[:, q] += np.bincount(idx, c[m, q] * w, H * W)
        say += np.bincount(idx, minlength=H * W)
    return (top / np.maximum(say, 1)[:, None] ** (1. if kalin else 0)).reshape(H, W, 3), (say == 0).reshape(H, W, 1)

def font(b):
    for f in ("/usr/share/fonts/opentype/inter/InterDisplay-Bold.otf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"):
        if os.path.exists(f): return ImageFont.truetype(f, b)

def kare(i):
    t = i / FPS; k = min(int(np.searchsorted(BAS, t + 1e-6, "right") - 1), len(SAHNE) - 1); u = t - BAS[k]; s = SAHNE[k]["sure"]
    x, y, c = bulut(k, u, t); a, bos = yaz(c, x, y, True)
    bul = lambda q, m: np.asarray(Image.fromarray((np.clip(q, 0, 1) * 255).astype(np.uint8), m).filter(ImageFilter.GaussianBlur(5))).astype(np.float32) / 255
    ort_ = bul(1. - bos[..., 0], "L")[..., None]; dol = bul(a, "RGB") / np.maximum(ort_, .12)
    a = a + bos * dol * .55 * np.clip((ort_ - .12) * 3, 0, 1)                                 # bosluklar: ayni rengin los tonu
    sx, sy, sc = seritler(k, u, t, VERI[k]["ren"])
    if "yuz" in SAHNE[k]:                                                                      # kurdeleler yuzden uzak dursun
        fx, fy, fr = SAHNE[k]["yuz"]; sc = sc * (1 - np.exp(-(((sx / W - fx) ** 2 + ((sy / H - fy) * 1.4) ** 2) / fr ** 2) ** 2))[:, None]
    a += yaz(sc, sx, sy, False)[0]
    iri = (VERI[k]["R"] * 997 % 1 < .016) & (c.sum(1) > .5)                                    # iri, kirpisan taneler
    kir = (.55 + .45 * np.sin(t * 7 + VERI[k]["R"][iri] * 60))[:, None]
    for dx, dy, w in ((0, 0, .8), (1, 1, .8), (-1, 0, .5), (2, 0, .5), (0, -1, .5), (0, 2, .5)): a += yaz(c[iri] * kir * w, x[iri] + dx, y[iri] + dy, True)[0]
    yx, yy, yb = YIL; p = (yb ** 3 * .8 * (.6 + .4 * np.sin(t * 3 + yb * 40)))[:, None] * np.array([.8, .88, 1.]); a += yaz(p, (yx + t * 6 * yb) % W, yy, False)[0]
    a += np.linspace(1, .4, H)[:, None, None] * np.array([.010, .012, .030]); a = np.clip(a, 0, 1)
    im = Image.fromarray((a * 255).astype(np.uint8)); kc = im.resize((270, 480), Image.BOX); par = Image.fromarray((np.asarray(kc) / 255. * np.clip(np.asarray(kc) / 255. - .12, 0, 1) * 255).astype(np.uint8))
    ha = sum(np.asarray(q.filter(ImageFilter.GaussianBlur(r)).resize((W, H), Image.BILINEAR)).astype(np.float32) * w for q, r, w in ((kc, 1.1, .16), (par, 9, .42)))
    par_ = np.clip((SURE - t) / .5, 0, 1); im = Image.fromarray(np.clip((a * 255 * .98 + ha) * par_, 0, 255).astype(np.uint8))
    # sol altta orijinal fotograf
    g = yum((u - (1.7 if k == 0 else .25)) / .3) * (1 - yum((u - (s - (.9 if k == len(SAHNE) - 1 else .3))) / .25))
    if g > .01:
        q = VERI[k]["kucuk"]; kut = Image.new("RGB", (q.width + 8, q.height + 8), (240, 240, 245)); kut.paste(q, (4, 4))
        im.paste(kut, (48, 1590 - kut.height + int(24 * (1 - g))), Image.new("L", kut.size, int(255 * g)))
    if k == 0:
        g = 1 - yum((u - 1.5) / .35)
        if g > .01:
            ust = Image.new("RGBA", (W, H)); gol = Image.new("RGBA", (W, H)); kw = dict(font=font(104), anchor="mm", align="center", spacing=18)
            ImageDraw.Draw(gol).multiline_text((W / 2, 800), YAZI, fill=(0, 0, 0, int(235 * g)), stroke_width=10, stroke_fill=(0, 0, 0, int(235 * g)), **kw)
            ImageDraw.Draw(ust).multiline_text((W / 2, 800), YAZI, fill=(255, 255, 255, int(255 * g)), **kw)
            im = Image.alpha_composite(Image.alpha_composite(im.convert("RGBA"), gol.filter(ImageFilter.GaussianBlur(12))), ust).convert("RGB")
    return im.tobytes()

def muzik(yol):
    """Ozgun elektronik parca, 120 bpm, La minor. Disaridan ses yok."""
    sr = 44100; N = int(sr * SURE); T = np.arange(N) / sr; r = np.random.default_rng(9); hz = lambda m: 440 * 2 ** ((m - 69) / 12)
    L, R, D, B = (np.zeros(N) for _ in range(4)); son = SURE - 1.5
    def koy(h, b, s, g=1.):
        i = max(0, int(b * sr)); s = s[:max(0, N - i)]; h[i:i + len(s)] += s * g
    def tes(f, x, n): return sum(np.sin(2 * np.pi * f * k * x) / k for k in range(1, n))
    x = np.arange(int(.3 * sr)) / sr; kick = np.sin(2 * np.pi * (48 * x + 6 * (1 - np.exp(-x * 32)))) * np.exp(-x * 11)
    clap = np.diff(r.standard_normal(len(x)), prepend=0) * np.exp(-x * 20) * .30; hh = np.diff(r.standard_normal(2000), prepend=0) * np.exp(-np.arange(2000) / 260) * .09
    yan = np.ones(N)
    for b in np.arange(1, son + .01, .5):
        koy(D, b, kick, .8); yan *= 1 - .6 * np.exp(-np.maximum(T - b, 0) * 10) * (T >= b); koy(D, b + .25, hh)
        if b >= 3 and round(b * 2) % 2 == 1 and b < son: koy(D, b, clap)
        if b >= 3: koy(D, b + .125, hh, .5); koy(D, b + .375, hh, .5)
    akor = [(45, (57, 60, 64)), (41, (57, 60, 65)), (48, (55, 60, 64)), (43, (55, 59, 62))]
    for j in range(int(np.ceil(SURE / 2))):
        kok, us = akor[j % 4]; b0 = j * 2.; z = np.clip((T - b0 + .1) / .2, 0, 1) * np.clip((b0 + 2.1 - T) / .2, 0, 1)
        for m in us:
            for d, s in ((-.09, .85), (.09, .15)): q = tes(hz(m + d), T + m, 8) * z * .045; L += q * s; R += q * (1 - s)
        for k in range(16):
            tt = b0 + k * .125; n = (us + (us[0] + 12,))[(0, 2, 1, 3, 2, 1, 3, 2)[k % 8]] + 12; xx = np.arange(int(.22 * sr)) / sr
            q = tes(hz(n), xx, 3 + int(5 * min(1, tt / 6))) * np.exp(-xx * 13) * np.clip(xx / .003, 0, 1) * .12
            if tt < son + .5: koy(L, tt, q, 1 if k % 2 else .45); koy(R, tt, q, .45 if k % 2 else 1); koy(R, tt + .1875, q, .3); koy(L, tt + .375, q, .22)
        for k in range(8):
            if 1 <= b0 + k * .25 < son and k % 2: xx = np.arange(int(.23 * sr)) / sr; koy(B, b0 + k * .25, tes(hz(kok - 12), xx, 7) * np.exp(-xx * 5) * np.clip(xx / .004, 0, 1) * .34)
    yuk = r.standard_normal(sr); koy(L, 0, np.diff(yuk, prepend=0) * np.linspace(0, 1, sr) ** 3 * .22); koy(R, 0, np.diff(yuk, prepend=0) * np.linspace(0, 1, sr) ** 3 * .22)
    for b in BAS[1:-1]:                                                                          # sahne gecis supurmesi
        n = int(.35 * sr); q = np.diff(r.standard_normal(n), prepend=0) * np.linspace(0, 1, n) ** 2 * .16; koy(L, b - .35, q); koy(R, b - .35, q)
    n2 = 1 << 20; ns = int(1.6 * sr)
    def yanki(s):
        ir = np.convolve(r.standard_normal(ns), np.ones(5) / 5, "same") * np.exp(-np.arange(ns) / sr * 3.6); ir /= np.sqrt((ir ** 2).sum()); return s + .28 * np.fft.irfft(np.fft.rfft(s, n2) * np.fft.rfft(ir, n2), n2)[:N]
    S = np.tanh((np.stack([yanki(L * yan), yanki(R * yan)], 1) + (B * yan + D)[:, None]) * 1.1) * np.clip((SURE - T) / 1., 0, 1)[:, None]; S = S / np.abs(S).max() * .85
    with wave.open(yol, "wb") as w: w.setnchannels(2); w.setsampwidth(2); w.setframerate(sr); w.writeframes((S * 32767).astype("<i2").tobytes())

if __name__ == "__main__":
    cikti = sys.argv[2]
    if cikti.endswith(".png"): Image.frombytes("RGB", (W, H), kare(int(float(sys.argv[3]) * FPS))).save(cikti); sys.exit()
    muzik(cikti + ".wav")
    ff = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-i", cikti + ".wav", "-c:v", "libx264", "-crf", "21",
        "-preset", "veryfast", "-maxrate", "18M", "-bufsize", "30M", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-af", "loudnorm=I=-14:TP=-1.5", "-ar", "44100", "-t", str(SURE), "-movflags", "+faststart", cikti], stdin=subprocess.PIPE)
    with Pool(4) as p:
        for b in p.imap(kare, range(int(FPS * SURE)), chunksize=6): ff.stdin.write(b)
    ff.stdin.close(); sys.exit(ff.wait())
