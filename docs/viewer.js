'use strict';
const $=id=>document.getElementById(id);
const ns='http://www.w3.org/2000/svg';
const fmt=(x,n=2)=>x.toLocaleString('fr-FR',{minimumFractionDigits:n,maximumFractionDigits:n});
function svg(tag,attrs={},text=''){
  const e=document.createElementNS(ns,tag); for(const [k,v] of Object.entries(attrs))e.setAttribute(k,v);
  if(text)e.textContent=text;return e;
}
let mode='sensitivity', clip, playing=false, frame=0, start=0, offset=0, cursor;
function setup(){
  stop(); $('sim').setAttribute('aria-pressed',String(mode==='sensitivity'));
  $('real').setAttribute('aria-pressed',String(mode==='replay'));
  $('scene').replaceChildren(...DATA[mode].map((x,i)=>new Option(x.label,i)));
  $('legend-a').textContent=mode==='sensitivity'?'Départ A':'Mesure IBM';
  $('legend-b').textContent=mode==='sensitivity'?'Départ B (+0,1°)':'Modèle physique';
  select();
}
function select(){
  stop();clip=DATA[mode][Number($('scene').value)];
  $('seek').max=clip.t.length-1;
  $('annotation').textContent=mode==='sensitivity'
    ?`Angles du départ A : ${clip.initial[0]}° et ${clip.initial[1]}°. Au départ B, le premier angle augmente de 0,1°. Les deux partent sans vitesse.`
    :'Le modèle part des 17 dernières images puis avance sans lire d’autre mesure. Visualisation à un quart de la vitesse réelle.';
  graph();show(0);
}
function arm(group,angles,dash){
  const [q1,q2]=angles; const x=94*Math.sin(q1),y=94*Math.cos(q1),u=x+72.38*Math.sin(q2),v=y+72.38*Math.cos(q2);
  group.replaceChildren(svg('path',{d:`M0 0 L${x} ${y} L${u} ${v}`,fill:'none','stroke-width':dash?3:5,'stroke-dasharray':dash?'8 5':'none','stroke-linecap':'round','stroke-linejoin':'round'}),
    svg('circle',{cx:x,cy:y,r:5,'stroke-width':2}),svg('circle',{cx:u,cy:v,r:7,'stroke-width':2}));
}
function graph(){
  const chart=$('chart'), top=13, bottom=117,left=42,right=285;
  const ymax=Math.max(.2,Math.ceil(Math.max(...clip.distance)*5)/5);
  const px=t=>left+(right-left)*t/clip.t.at(-1),py=d=>bottom-(bottom-top)*d/ymax;
  chart.replaceChildren();
  for(let i=0;i<=4;i++){
    const d=ymax*i/4,y=py(d);
    chart.append(svg('line',{x1:left,x2:right,y1:y,y2:y,stroke:'#e8e4e2'}),svg('text',{x:left-7,y:y+4,'text-anchor':'end'},`${fmt(d*100,0)} %`));
  }
  if(mode==='sensitivity')chart.append(svg('line',{x1:left,x2:right,y1:py(.1),y2:py(.1),stroke:'#a3805c','stroke-dasharray':'4 4'}));
  chart.append(svg('polyline',{points:clip.t.map((t,i)=>`${px(t)},${py(clip.distance[i])}`).join(' '),stroke:'#176b5b','stroke-width':2,fill:'none'}));
  chart.append(svg('text',{x:left,y:138},'0 s'),svg('text',{x:right,y:138,'text-anchor':'end'},`${fmt(clip.t.at(-1),0)} s`));
  cursor=svg('line',{y1:top,y2:bottom,stroke:'#251f21','stroke-width':1}); chart.append(cursor); cursor.position=px;
}
function show(i){
  frame=i; $('seek').value=i; $('time').value=`${fmt(clip.t[i])} s`;
  $('distance').textContent=`${fmt(100*clip.distance[i],1)} %`;
  arm($('pA'),clip.a[i],false);arm($('pB'),clip.b[i],true);
  const x=cursor.position(clip.t[i]); cursor.setAttribute('x1',x);cursor.setAttribute('x2',x);
}
function stop(){playing=false;$('play').textContent='Lecture';$('play').setAttribute('aria-label','Lecture');}
function tick(now){
  if(!playing)return;
  const t=offset+(now-start)*(mode==='replay'?.00025:.001);
  let i=Math.min(clip.t.length-1,Math.floor(t/(clip.t[1]-clip.t[0])));
  show(i);
  if(i===clip.t.length-1)stop();else requestAnimationFrame(tick);
}
$('play').addEventListener('click',()=>{
  if(playing){stop();return;}
  if(frame===clip.t.length-1)show(0);
  playing=true;start=performance.now();offset=clip.t[frame];
  $('play').textContent='Pause'; $('play').setAttribute('aria-label','Pause');requestAnimationFrame(tick);
});
$('sim').addEventListener('click',()=>{mode='sensitivity';setup();});
$('real').addEventListener('click',()=>{mode='replay';setup();});
$('scene').addEventListener('change',select);
$('seek').addEventListener('input',e=>{stop();show(Number(e.target.value));});
setup();
