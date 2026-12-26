# Tempo kontrolu: her satirin hece/sn hizini olcer, konusmaci medyanindan %12'den fazla sapanlari isaretler.
# Kullanim: python3 tempo.py <dir>   -> sapan satirlarin numaralarini yazar (gen.py <dir> <no...> ile yeniden uretilir)
import json,subprocess,sys,statistics as st
d=sys.argv[1];L=json.load(open(f'{d}/lines.json'));R=[]
# Turkcede hece sayisi = unlu sayisi
for i,l in enumerate(L):
    du=float(subprocess.check_output(['ffprobe','-v','error','-show_entries','format=duration','-of','csv=p=0',f'{d}/ses/{i:02d}.mp3']))
    w=sum(c in 'aeıioöuüâîûAEIİOÖUÜ' for c in l['tts']);R.append((i,l['who'],w,du,w/du))
bad=[]
for who in sorted({r[1] for r in R}):
    v=[r for r in R if r[1]==who and r[2]>=12];m=st.median([r[4] for r in v])
    print(f'{who}: medyan {m:.2f} hece/sn')
    for r in v:
        dev=(r[4]-m)/m
        if abs(dev)>.12:bad.append(r[0]);print(f'  satir {r[0]:2d}: {r[4]:.2f} h/sn ({dev:+.0%}) {"HIZLI" if dev>0 else "YAVAS"}')
print('YENIDEN:',' '.join(map(str,sorted(bad))) or 'yok')
