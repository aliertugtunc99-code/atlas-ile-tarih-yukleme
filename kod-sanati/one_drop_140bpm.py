"""One Drop'un sessiz, 140 BPM'e kilitli hali: 13.7 sn = 8 olcu. Lale 3.43, kubbe 6.85, galaksi 10.28. saniyede.
python3 one_drop_140bpm.py cikti.mp4"""
import subprocess, sys
from multiprocessing import Pool
import one_drop as o
SURE = 8 * 4 * 60 / 140.15; KARE = round(SURE * o.FPS); _h = o.hikaye
o.hikaye = lambda v: _h(v * o.SURE / SURE)

if __name__ == "__main__":
    ff = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{o.W}x{o.H}", "-r", str(o.FPS), "-i", "-", "-c:v", "libx264", "-crf", "20",
        "-preset", "veryfast", "-maxrate", "16M", "-bufsize", "28M", "-pix_fmt", "yuv420p", "-movflags", "+faststart", sys.argv[1]], stdin=subprocess.PIPE)
    with Pool(4) as p:
        for b in p.imap(o.kare, range(KARE), chunksize=6): ff.stdin.write(b)
    ff.stdin.close(); sys.exit(ff.wait())
