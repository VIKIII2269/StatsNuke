/* Shared helpers for every lab and figure: maths, random numbers, DOM and SVG builders. */
"use strict";
/* ================================================================ utilities */
const $=s=>document.querySelector(s);
const esc=s=>String(s).replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const f=(x,d=3)=>Number.isFinite(x)?(+x).toFixed(d):"–";
const pct=x=>Number.isFinite(x)?Math.round(x)+"%":"–";
const clamp=(x,a,b)=>Math.max(a,Math.min(b,x));
const LETTERS="ABCDEFGHIJ";
const REPO="https://github.com/VIKIII2269/StatsNuke/blob/claude/fervent-wozniak-v2fed0/";
function lgamma(z){const g=7,c=[0.99999999999980993,676.5203681218851,-1259.1392167224028,771.32342877765313,-176.61502916214059,12.507343278686905,-0.13857109526572012,9.9843695780195716e-6,1.5056327351493116e-7];if(z<0.5)return Math.log(Math.PI/Math.sin(Math.PI*z))-lgamma(1-z);z-=1;let x=c[0];for(let i=1;i<g+2;i++)x+=c[i]/(z+i);const t=z+g+0.5;return 0.5*Math.log(2*Math.PI)+(z+0.5)*Math.log(t)-t+Math.log(x)}
const pois=(k,l)=>Math.exp(k*Math.log(l)-l-lgamma(k+1));
const nbin=(k,m,s)=>Math.exp(lgamma(k+s)-lgamma(s)-lgamma(k+1)+s*Math.log(s/(s+m))+k*Math.log(m/(s+m)));
const sig=x=>1/(1+Math.exp(-x));
function erf(x){const t=1/(1+0.3275911*Math.abs(x));const y=1-(((((1.061405429*t-1.453152027)*t)+1.421413741)*t-0.284496736)*t+0.254829592)*t*Math.exp(-x*x);return x>=0?y:-y}
const Phi=x=>0.5*(1+erf(x/Math.SQRT2));
function bisect(fn,a,b,it=100){let fa=fn(a);for(let i=0;i<it;i++){const m=(a+b)/2,fm=fn(m);if((fm>0)===(fa>0)){a=m;fa=fm}else b=m}return (a+b)/2}
function rng(seed){let s=seed%2147483647;if(s<=0)s+=2147483646;return()=>(s=s*16807%2147483647)/2147483647}
function poisDraw(l,r){let L=Math.exp(-l),k=0,p=1;do{k++;p*=r()}while(p>L);return k-1}
function normDraw(r){return Math.sqrt(-2*Math.log(r()+1e-12))*Math.cos(2*Math.PI*r())}
function gammaDraw(a,r){if(a<1)return gammaDraw(a+1,r)*Math.pow(r(),1/a);const d=a-1/3,c=1/Math.sqrt(9*d);for(;;){let x,v;do{x=normDraw(r);v=1+c*x}while(v<=0);v=v*v*v;const u=r();if(u<1-0.0331*x**4||Math.log(u)<0.5*x*x+d*(1-v+Math.log(v)))return d*v}}

/* ---- tiny DOM builders for labs */
function mk(html){const t=document.createElement("template");t.innerHTML=html.trim();return t.content.firstElementChild}
function lab(root,title,lead){const el=mk(`<section class="lab"><h3>${esc(title)}</h3><p class="lead">${lead}</p><div class="body"></div></section>`);root.append(el);return el.querySelector(".body")}
function controls(host,specs,onChange){const box=mk('<div class="ctl"></div>');const val={};
 for(const s of specs){val[s.id]=s.value;
  if(s.type==="select"){const l=mk(`<label>${esc(s.label)}<select>${s.options.map(o=>`<option value="${esc(o[0])}">${esc(o[1])}</option>`).join("")}</select></label>`);const sel=l.querySelector("select");sel.value=s.value;sel.oninput=()=>{val[s.id]=sel.value;onChange(val)};box.append(l);continue}
  if(s.type==="text"){const l=mk(`<label>${esc(s.label)}<input type="text" spellcheck="false"></label>`);const i=l.querySelector("input");i.value=s.value;i.oninput=()=>{val[s.id]=i.value;onChange(val)};box.append(l);continue}
  const l=mk(`<label><span class="lv"><span>${esc(s.label)}</span><b></b></span><input type="range" min="${s.min}" max="${s.max}" step="${s.step}"></label>`);
  const i=l.querySelector("input"),b=l.querySelector("b");i.value=s.value;const show=()=>b.textContent=s.fmt?s.fmt(+i.value):i.value;show();
  i.oninput=()=>{val[s.id]=+i.value;show();onChange(val)};box.append(l)}
 host.append(box);return val}
function figure(host,cls,draw){const box=mk(`<div class="fig ${cls||""}"><svg></svg></div>`);host.append(box);const svg=box.querySelector("svg");
 const run=()=>{const W=box.clientWidth,H=box.clientHeight;if(W<10)return;svg.setAttribute("viewBox",`0 0 ${W} ${H}`);svg.innerHTML=draw(W,H)};
 const ro=new ResizeObserver(run);ro.observe(box);return run}
function readout(host,items){const el=mk('<div class="readout"></div>');host.append(el);return vals=>{el.innerHTML=items.map(([k,lab])=>`<div><b>${esc(vals[k])}</b><span>${esc(lab)}</span></div>`).join("")}}
function split(host){const g=mk('<div class="labgrid"><div class="l"></div><div class="r"></div></div>');host.append(g);return [g.querySelector(".l"),g.querySelector(".r")]}
/* bar chart: items {label,value,hi,ghost} */
function barsSVG(W,H,items,opt={}){const m={l:38,r:10,t:18,b:28};const n=items.length;const maxV=opt.max||Math.max(1e-9,...items.map(d=>Math.max(d.value,d.ghost||0)));
 const bw=(W-m.l-m.r)/n;const y=v=>H-m.b-(H-m.t-m.b)*v/maxV;let s="";
 const ticks=4;for(let i=0;i<=ticks;i++){const v=maxV*i/ticks,yy=y(v);s+=`<line x1="${m.l}" x2="${W-m.r}" y1="${yy}" y2="${yy}" stroke="var(--line)"/><text x="${m.l-6}" y="${yy+4}" text-anchor="end" font-size="11">${opt.pct?Math.round(v*100)+"%":+v.toFixed(2)}</text>`}
 const every=Math.ceil(n/Math.max(1,Math.floor((W-m.l)/26)));
 items.forEach((d,i)=>{const x=m.l+i*bw;const c=d.hi?"var(--accent)":"color-mix(in srgb,var(--accent) 35%,var(--soft))";
  s+=`<rect x="${x+bw*.12}" y="${y(d.value)}" width="${bw*.76}" height="${Math.max(0,H-m.b-y(d.value))}" fill="${d.color||c}" rx="2"/>`;
  if(d.ghost!=null)s+=`<line x1="${x+bw*.1}" x2="${x+bw*.9}" y1="${y(d.ghost)}" y2="${y(d.ghost)}" stroke="var(--coral)" stroke-width="2.5"/>`;
  if(i%every===0)s+=`<text x="${x+bw/2}" y="${H-m.b+16}" text-anchor="middle" font-size="11">${esc(d.label)}</text>`});
 if(opt.title)s+=`<text x="${m.l}" y="12" font-size="12" font-weight="600">${esc(opt.title)}</text>`;return s}
function axes(W,H,m,x0,x1,y0,y1,xl,yl,fmtx=v=>+v.toFixed(2),fmty=v=>+v.toFixed(2)){const X=v=>m.l+(W-m.l-m.r)*(v-x0)/(x1-x0),Y=v=>H-m.b-(H-m.t-m.b)*(v-y0)/(y1-y0);let s="";
 for(let i=0;i<=4;i++){const v=y0+(y1-y0)*i/4;s+=`<line x1="${m.l}" x2="${W-m.r}" y1="${Y(v)}" y2="${Y(v)}" stroke="var(--line)"/><text x="${m.l-6}" y="${Y(v)+4}" text-anchor="end" font-size="11">${fmty(v)}</text>`}
 const nx=W<520?3:5;for(let i=0;i<=nx;i++){const v=x0+(x1-x0)*i/nx;s+=`<text x="${X(v)}" y="${H-m.b+16}" text-anchor="middle" font-size="11">${fmtx(v)}</text>`}
 if(xl)s+=`<text x="${W-m.r}" y="${H-4}" text-anchor="end" font-size="11" fill="var(--mute)">${esc(xl)}</text>`;if(yl)s+=`<text x="${m.l}" y="12" font-size="11" fill="var(--mute)">${esc(yl)}</text>`;return {X,Y,s}}
const path=pts=>pts.map((p,i)=>(i?"L":"M")+p[0].toFixed(1)+","+p[1].toFixed(1)).join("");

/* ================================================================ FPL & model maths used by labs */
function devig(odds,method){const pi=odds.map(o=>1/o),S=pi.reduce((a,b)=>a+b,0);
 if(method==="mult")return pi.map(p=>p/S);
 if(method==="power"){if(Math.abs(S-1)<1e-12)return pi;const c=bisect(c=>pi.reduce((a,p)=>a+p**c,0)-1,1e-6,50);const q=pi.map(p=>p**c),t=q.reduce((a,b)=>a+b,0);return q.map(x=>x/t)}
 if(S<=1)return pi.map(p=>p/S);const probs=z=>pi.map(p=>(Math.sqrt(z*z+4*(1-z)*p*p/S)-z)/(2*(1-z)));const z=bisect(z=>probs(z).reduce((a,b)=>a+b,0)-1,0,0.999);return probs(z)}
function dcGrid(lh,la,rho,K=10){const g=[];let t=0;for(let i=0;i<=K;i++){g.push([]);for(let j=0;j<=K;j++){let v=pois(i,lh)*pois(j,la);if(i===0&&j===0)v*=1-lh*la*rho;if(i===0&&j===1)v*=1+lh*rho;if(i===1&&j===0)v*=1+la*rho;if(i===1&&j===1)v*=1-rho;v=Math.max(v,1e-300);g[i].push(v);t+=v}}return g.map(r=>r.map(v=>v/t))}
function markets(g){let h=0,d=0,a=0,o=0,b=0;g.forEach((r,i)=>r.forEach((v,j)=>{if(i>j)h+=v;else if(i===j)d+=v;else a+=v;if(i+j>2.5)o+=v;if(i>0&&j>0)b+=v}));return {home:h,draw:d,away:a,over:o,btts:b,csHome:g.reduce((s,r)=>s+r[0],0),csAway:g[0].reduce((s,v)=>s+v,0)}}
const RULES={app:[1,2],goal:{GK:10,DEF:6,MID:5,FWD:4},assist:3,cs:{GK:4,DEF:4,MID:1,FWD:0},saves:3,pensave:5,penmiss:-2,yellow:-1,red:-3,og:-2};
function fplPoints(e){const p=e.position,m=e.minutes,out={};if(m<=0)return {total:0,parts:{}};
 out.appearance=m>=60?2:1;out.goals=(e.goals||0)*RULES.goal[p];out.assists=(e.assists||0)*3;
 out.clean_sheet=(m>=60&&!(e.conceded>0))?RULES.cs[p]:0;out.goals_conceded=(p==="GK"||p==="DEF")?-Math.floor((e.conceded||0)/2):0;
 out.saves=Math.floor((e.saves||0)/3);out.penalty_saves=(e.pensaved||0)*5;out.penalty_misses=(e.penmissed||0)*-2;out.yellow=(e.yellow||0)*-1;out.red=(e.red||0)*-3;out.own_goals=(e.og||0)*-2;
 const cbit=(e.cbi||0)+(e.tackles||0);out.defensive=p==="DEF"?(cbit>=10?2:0):(p==="GK"?0:(cbit+(e.recoveries||0)>=12?2:0));out.bonus=e.bonus||0;
 const parts=Object.fromEntries(Object.entries(out).filter(([,v])=>v));return {total:Object.values(out).reduce((a,b)=>a+b,0),parts}}
function compRanks(b){return b.map(x=>1+b.filter(y=>y>x).length)}


/* ---- registry: LABS[moduleId] = [fn(root), ...]; a lesson line <!-- viz ID --> or <!-- viz ID/n --> mounts LABS[ID][n] inline */
const LABS={};
function mountLab(slot,id,n){const fn=(LABS[id]||[])[n];if(!fn){slot.append(mk('<div class="empty">Figure not found.</div>'));return}
 try{fn(slot)}catch(e){console.warn(e);slot.append(mk('<div class="empty">This figure failed to load.</div>'))}}
const lazyIO=("IntersectionObserver" in window)?new IntersectionObserver(es=>es.forEach(e=>{if(e.isIntersecting){lazyIO.unobserve(e.target);const t=e.target;mountLab(t,t.dataset.id,+t.dataset.n)}}),{rootMargin:"400px"}):null;
function mountLazy(slot){if(lazyIO)lazyIO.observe(slot);else mountLab(slot,slot.dataset.id,+slot.dataset.n)}
/* ---- small extras used by the LLM and agent labs */
function heatSVG(W,H,M,opt={}){const r=M.length,c=M[0].length,m={l:opt.l??60,t:opt.t??60,r:8,b:8};const cw=(W-m.l-m.r)/c,ch=(H-m.t-m.b)/r;const mx=opt.max??Math.max(...M.flat()),mn=opt.min??Math.min(0,...M.flat());let s="";
 M.forEach((row,i)=>row.forEach((v,j)=>{const a=mx>mn?(v-mn)/(mx-mn):0;const masked=opt.mask&&opt.mask(i,j);s+=`<rect x="${m.l+j*cw}" y="${m.t+i*ch}" width="${cw-1}" height="${ch-1}" rx="3" fill="${masked?"var(--line)":`color-mix(in srgb,var(--accent) ${Math.round(8+92*a)}%,var(--soft))`}"/>`;
  if(opt.values&&cw>30&&!masked)s+=`<text x="${m.l+j*cw+cw/2}" y="${m.t+i*ch+ch/2+4}" text-anchor="middle" font-size="11">${opt.values(v)}</text>`}));
 (opt.rows||[]).forEach((t,i)=>s+=`<text x="${m.l-6}" y="${m.t+i*ch+ch/2+4}" text-anchor="end" font-size="12">${esc(t)}</text>`);
 (opt.cols||[]).forEach((t,j)=>s+=`<text transform="translate(${m.l+j*cw+cw/2},${m.t-6}) rotate(-40)" font-size="12">${esc(t)}</text>`);return s}
function lineSVG(W,H,series,o={}){const m={l:48,r:12,t:20,b:30};const xs=series.flatMap(s=>s.pts.map(p=>p[0])),ys=series.flatMap(s=>s.pts.map(p=>p[1])).filter(Number.isFinite);
 const x0=o.x0??Math.min(...xs),x1=o.x1??Math.max(...xs),y0=o.y0??Math.min(...ys),y1=o.y1??Math.max(...ys);const A=axes(W,H,m,x0,x1===x0?x0+1:x1,y0,y1===y0?y0+1:y1,o.xl,o.yl,o.fx,o.fy);let s=A.s;
 series.forEach((se,k)=>{const pts=se.pts.filter(p=>Number.isFinite(p[1])).map(p=>[A.X(p[0]),A.Y(clamp(p[1],y0,y1))]);s+=`<path d="${path(pts)}" fill="none" stroke="${se.color||"var(--accent)"}" stroke-width="${se.w||2.5}" ${se.dash?`stroke-dasharray="${se.dash}"`:""}/>`;
  if(se.label&&pts.length){const p=pts[pts.length-1];s+=`<text x="${Math.min(p[0],W-m.r-4)}" y="${p[1]-6}" text-anchor="end" font-size="12" fill="${se.color||"var(--accent)"}">${esc(se.label)}</text>`}});
 if(o.vx!=null)s+=`<line x1="${A.X(o.vx)}" x2="${A.X(o.vx)}" y1="${m.t}" y2="${H-m.b}" stroke="var(--coral)" stroke-dasharray="4 4"/>`;return {s,A}}
const softmax=(z,T=1)=>{const m=Math.max(...z);const e=z.map(v=>Math.exp((v-m)/T));const s=e.reduce((a,b)=>a+b,0);return e.map(v=>v/s)};
const sum=a=>a.reduce((x,y)=>x+y,0);
const fmtBig=x=>{const a=Math.abs(x);return a>=1e12?(x/1e12).toFixed(2)+" T":a>=1e9?(x/1e9).toFixed(2)+" B":a>=1e6?(x/1e6).toFixed(2)+" M":a>=1e3?(x/1e3).toFixed(1)+" k":(+x).toFixed(a<10?2:0)};
const fmtBytes=b=>{const u=["B","KB","MB","GB","TB","PB"];let i=0;while(b>=1024&&i<u.length-1){b/=1024;i++}return (b>=100?b.toFixed(0):b.toFixed(1))+" "+u[i]};
const C3=["var(--accent)","var(--coral)","var(--warn)","#6b7cff","#b062d6"];
