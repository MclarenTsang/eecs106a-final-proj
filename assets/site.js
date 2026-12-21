'use strict';
const $=(s,root=document)=>root.querySelector(s)
const all=(s,root=document)=>Array.from(root.querySelectorAll(s))
function menuOpen(open){
 $('#links').classList.toggle('open',open)
 $('#menu').setAttribute('aria-expanded',open)
 $('#menu').textContent=open?'Close −':'Menu ＋'
}
$('#menu').onclick=()=>menuOpen(!$('#links').classList.contains('open'))
document.addEventListener('click',e=>{if(!e.target.closest('#menu'))menuOpen(false)})
document.addEventListener('keydown',e=>{if(e.key==='Escape'&&$('#links').classList.contains('open')){menuOpen(false);$('#menu').focus()}})
all('.choices button').forEach(btn=>btn.onclick=()=>{
 for(const other of all('.choices button')){
  other.setAttribute('aria-pressed',other===btn)
  const panel=document.getElementById(other.getAttribute('aria-controls'))
  if(other!==btn)all('video',panel).forEach(video=>video.pause())
  panel.hidden=other!==btn
 }
})
for(const el of all('.math')){
 try{katex.render(el.textContent,el,{displayMode:true,throwOnError:true})}
 catch(e){console.error(e)}
}
function reveal(){
 const anchor=document.getElementById(location.hash.slice(1))
 if(anchor?.id==='head-tracking'){
  $('.choices button[aria-controls="panel1"]').click()
  $('.choices').scrollIntoView({behavior:'instant'})
 }
 if(anchor?.classList.contains('formula')){
  $('details',anchor).open=true
  anchor.scrollIntoView({behavior:'instant'})
 }
}
window.addEventListener('hashchange',reveal)
if(location.hash)window.addEventListener('load',reveal)
const blue='#a3dafa',gold='#ffc48e',dim='#58729c'
function line(x,y,a,b,color=dim,dash=''){return '<line x1="'+x+'" y1="'+y+'" x2="'+a+'" y2="'+b+'" stroke="'+color+'" stroke-width="2" stroke-dasharray="'+dash+'"/>'}
function dot(x,y,r,c){return '<circle cx="'+x+'" cy="'+y+'" r="'+r+'" fill="'+c+'"/>'}
function label(x,y,t,c='#eef5ff',align='middle'){return '<text x="'+x+'" y="'+y+'" text-anchor="'+align+'" fill="'+c+'">'+t+'</text>'}
function curve(points,c){return '<polyline fill="none" stroke="'+c+'" stroke-width="4" points="'+points.join(' ')+'"/>'}
function plot(el,svg,message){
 $('.view',el).innerHTML='<svg viewBox="0 0 620 270" role="img" aria-label="'+message+'">'+svg+'</svg>'
 $('output',el).textContent=message
}
function experiment(id,render){
 const el=document.getElementById(id)
 if(!el)return
 const input=$('input',el),buttons=all('.actions button',el)
 const draw=()=>render(el,Number(input?.value),buttons)
 if(input)input.oninput=draw
 draw()
}
let swapped=false
experiment('sight',(el,angle,[swap,reset])=>{
 swap.onclick=()=>{swapped=!swapped;$('input',el).oninput()}
 reset.onclick=()=>{swapped=false;$('input',el).value=0;$('input',el).oninput()}
 const near=swapped?'Bottle':'TurtleBot',far=swapped?'TurtleBot':'Bottle'
 let s='<path d="M80 134 L615 -277 L615 545Z" fill="#4c9beb44" transform="rotate('+(-angle)+' 80 134)"/>'
 s+=line(80,134,300,134,blue)+line(300,134,512,134,gold,'7 6')
 s+=dot(80,134,17,blue)+dot(300,134,swapped?14:29,gold)+dot(512,134,swapped?29:14,gold)
 s+=label(80,94,'Reachy')+label(300,80,near)+label(512,80,far)+label(396,186,'Occluded ray',gold)
 s+=line(24,245,114,245)+line(24,245,24,176)+label(139,251,'+X')+label(25,166,'+Y')+label(310,250,'World frame · top view')
 plot(el,s,Math.abs(angle)>37.5?'Pan '+angle+'° · Both centers lie outside the 75° view.':'Pan '+angle+'° · '+near+' blocks the center of the '+far+' sightline. Turning in place cannot see through it.')
})
if($('#grid')){
 const el=$('#grid'),board=$('.view',el),[add,block,reset]=all('.actions button',el)
 const W=15,N=135,start=61,end=73,wall=new Set(),cells=[]
 const col=i=>i%W,row=i=>Math.floor(i/W)
 const h=i=>{const a=Math.abs(col(i)-col(end)),b=Math.abs(row(i)-row(end));return Math.max(a,b)+(Math.SQRT2-1)*Math.min(a,b)}
 function route(){
  const open=new Set([start]),cost=Array(N).fill(Infinity),prev=[]
  cost[start]=0
  while(open.size){
   const i=[...open].reduce((a,b)=>cost[a]+h(a)<=cost[b]+h(b)?a:b)
   if(i===end){const p=[];for(let j=i;j!==undefined;j=prev[j])p.push(j);return [p,cost[i]]}
   open.delete(i)
   for(let x=-1;x<=1;x++)for(let y=-1;y<=1;y++){
    const j=i+x+W*y
    if(j<0||j>=N||Math.abs(col(i)-col(j))>1||wall.has(j)||wall.has(i+x)||wall.has(i+W*y))continue
    const d=cost[i]+Math.hypot(x,y)
    if(d<cost[j]){cost[j]=d;prev[j]=i;open.add(j)}
   }
  }
  return [[],Infinity]
 }
 function paint(){
  const [p,d]=route()
  cells.forEach((c,i)=>{
   c.className=i===start?'start':i===end?'end':wall.has(i)?'block':p.includes(i)?'path':i>start&&i<end?'old':''
   c.textContent=i===start?'S':i===end?'G':wall.has(i)?'×':''
   c.setAttribute('aria-label','Row '+(row(i)+1)+', column '+(col(i)+1)+' '+(c.className||'free'))
   c.setAttribute('aria-pressed',wall.has(i))
  })
  $('output',el).textContent=p.length?'Route length '+d.toFixed(2)+' cells · '+wall.size+' occupied · original length 12 cells':'No route to the goal. The robot planner can also seek a partial endpoint.'
 }
 board.classList.add('board')
 for(let i=0;i<N;i++){
  const c=document.createElement('button');c.tabIndex=i===0?0:-1;c.onfocus=()=>{cells.forEach(cell=>cell.tabIndex=cell===c?0:-1)};c.disabled=i===start||i===end
  c.onclick=()=>{if(!wall.delete(i))wall.add(i);paint()}
  c.onkeydown=e=>{const delta={ArrowDown:W,ArrowUp:-W,ArrowLeft:-1,ArrowRight:1}[e.key];if(delta){e.preventDefault();let j=i+delta;if(cells[j]?.disabled)j+=delta;cells[j]?.focus()}}
  cells.push(c);board.append(c)
 }
 add.onclick=()=>{const i=route()[0].filter(v=>v!==start&&v!==end);if(i.length)wall.add(i[Math.floor(i.length/2)]);paint()}
 block.onclick=()=>{for(let i=7;i<N;i+=W)wall.add(i);paint()}
 reset.onclick=()=>{wall.clear();paint()}
 wall.add(67);paint()
}
