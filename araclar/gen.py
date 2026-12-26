import json, subprocess, sys, os
d=sys.argv[1];os.chdir(d);os.makedirs('ses/raw',exist_ok=True)
L=json.load(open('lines.json')); V={'A':'lxZLq5dcyw12UangGJgN','T':'pqHfZKP75CvOlQylNhV4'}
# sadece bas/son sessizligi kirp; cumle ici nefes ve vurgu duraklarini koru
FX="silenceremove=start_periods=1:start_threshold=-45dB,areverse,silenceremove=start_periods=1:start_threshold=-45dB,areverse,loudnorm=I=-15:TP=-1.5:LRA=9"
only=[int(x) for x in sys.argv[2:]] or range(len(L))
for i in only:
    l=L[i];fn=f'ses/{i:02d}.mp3'
    if 'src' in l:
        subprocess.run(['cp',l['src'] if isinstance(l['src'],str) else f"/home/user/deniz/ses/{l['src']:02d}.mp3",fn],check=True);continue
    if l['who']=='A': vs={"stability":0.5,"similarity_boost":0.8,"style":0.3,"use_speaker_boost":True,"speed":1.05}
    else: vs={"stability":0.5,"similarity_boost":0.8,"style":0.35,"use_speaker_boost":True}
    body={"text":l['tts'],"model_id":"eleven_multilingual_v2","language_code":"tr","voice_settings":vs,"seed":1453}
    # ayni konusmacinin komsu satirlari: tonlama ve tempo satirlar arasinda tutarli kalsin
    pv=[x['tts'] for x in L[:i] if x['who']==l['who']][-1:];nx=[x['tts'] for x in L[i+1:] if x['who']==l['who']][:1]
    if pv:body['previous_text']=pv[0]
    if nx:body['next_text']=nx[0]
    raw=f'ses/raw/{i:02d}.mp3'
    r=subprocess.run(['curl','-s','-m','180','-o',raw,'-w','%{http_code}','-X','POST','https://api.elevenlabs.io/v1/text-to-speech/'+V[l['who']],'-H','Content-Type: application/json','-d',json.dumps(body)],capture_output=True,text=True)
    if l['who']=='A': subprocess.run(['ffmpeg','-y','-loglevel','error','-i',raw,'-af',FX,'-ar','44100','-b:a','192k',fn],check=True)
    else: subprocess.run(['cp',raw,fn])
    dd=subprocess.check_output(['ffprobe','-v','error','-show_entries','format=duration','-of','csv=p=0',fn]).decode().strip()
    print(d,i,r.stdout,dd,flush=True)
