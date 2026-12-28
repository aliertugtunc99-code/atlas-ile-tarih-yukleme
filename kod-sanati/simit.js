// node simit.js cikti.mp4 ses.wav  |  node simit.js kareler KLASOR 1.5 4 9 ...
const {chromium}=require('playwright'),{spawn,spawnSync}=require('child_process'),fs=require('fs'),path=require('path');
const FPS=30,SURE=30,ISCI=4,al=(p,t)=>p.evaluate(t=>{ciz(t);return cv.toDataURL('image/jpeg',.94).split(',')[1]},t).then(b=>Buffer.from(b,'base64'));
(async()=>{const br=await chromium.launch(),ac=async()=>{const p=await br.newPage({viewport:{width:1080,height:1920}});p.on('pageerror',e=>{console.error(e.message);process.exitCode=1});await p.goto('file://'+path.join(__dirname,'simit.html'));return p};
 if(process.argv[2]==='kareler'){const p=await ac();for(const t of process.argv.slice(4))fs.writeFileSync(path.join(process.argv[3],`m${t}.jpg`),await al(p,+t));return br.close()}
 const out=process.argv[2],N=FPS*SURE,par=[];
 await Promise.all([...Array(ISCI)].map(async(_,k)=>{const p=await ac(),f=`${out}.${k}.mp4`;par.push([k,f]);const ff=spawn('ffmpeg',['-y','-v','error','-f','image2pipe','-c:v','mjpeg','-r',FPS,'-i','-','-c:v','libx264','-preset','veryfast','-crf','19','-pix_fmt','yuv420p','-threads','1',f],{stdio:['pipe','inherit','inherit']});
  for(let i=Math.round(N*k/ISCI);i<Math.round(N*(k+1)/ISCI);i++)if(!ff.stdin.write(await al(p,i/FPS)))await new Promise(r=>ff.stdin.once('drain',r));ff.stdin.end();await new Promise(r=>ff.on('close',r))}));await br.close();
 par.sort((a,b)=>a[0]-b[0]);fs.writeFileSync(out+'.txt',par.map(x=>`file '${path.resolve(x[1])}'`).join('\n'));
 const r=spawnSync('ffmpeg',['-y','-v','error','-f','concat','-safe','0','-i',out+'.txt','-i',process.argv[3],'-map','0:v','-map','1:a','-c:v','copy','-c:a','aac','-b:a','192k','-af','loudnorm=I=-15:TP=-1.5','-ar','44100','-t',SURE,'-movflags','+faststart',out],{stdio:'inherit'});par.forEach(x=>fs.unlinkSync(x[1]));fs.unlinkSync(out+'.txt');process.exit(r.status)})();
