/* Track L labs: interactive figures for the LLM maths & engineering modules. */
"use strict";
/* shared: the svg inside the last figure appended to host, and pointer position in its own units */
const lastSVG=host=>host.lastElementChild.querySelector("svg");
const ptr=(svg,e)=>{const r=svg.getBoundingClientRect();return [e.clientX-r.left,e.clientY-r.top]};
function drag(svg,onMove){let on=false;svg.style.touchAction="none";
 svg.addEventListener("pointerdown",e=>{on=true;svg.setPointerCapture(e.pointerId);onMove(...ptr(svg,e),true)});
 svg.addEventListener("pointermove",e=>{if(on)onMove(...ptr(svg,e),false)});
 svg.addEventListener("pointerup",()=>on=false);svg.addEventListener("pointercancel",()=>on=false)}
const arrowDefs=(id,color)=>`<defs><marker id="${id}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" fill="${color}"/></marker></defs>`;
const logFmt=v=>v>=1e-2&&v<1e3?(+v.toPrecision(3)).toString():v.toExponential(1);

/* ================================================================ L00 big picture */
const TOY_CORPUS=`the cat sat on the mat . the cat sat on the sofa . the dog sat on the floor . the dog chased the cat . the cat chased the mouse . a cat slept on the sofa . the dog slept on the mat . the mouse ran under the sofa . the cat ran after the mouse . a dog ran after the ball . the ball rolled under the sofa . the cat sat on the roof . the moon rose over the roof . the dog barked at the moon .`;
function bigramModel(text){const w=text.trim().split(/\s+/);const vocab=[...new Set(w)];const idx=Object.fromEntries(vocab.map((t,i)=>[t,i]));const C=vocab.map(()=>vocab.map(()=>0));for(let i=0;i+1<w.length;i++)C[idx[w[i]]][idx[w[i+1]]]++;return {vocab,idx,C}}
function hashVec(s,d=10){let h=2166136261;for(const c of s){h^=c.charCodeAt(0);h=Math.imul(h,16777619)}const r=rng(Math.abs(h)%2147483646+1);return Array.from({length:d},()=>normDraw(r))}
LABS["L00"]=[root=>{const b=lab(root,"From text to next token, one stage at a time","Type a prompt. Watch it become tokens, ids and vectors, then a probability for every possible next word. This toy model only looks at the last word (a bigram); a real LLM's transformer blocks let every position use the whole context.");
 const M=bigramModel(TOY_CORPUS);const [L,R]=split(b);
 const flow=mk('<div class="flow"></div>');L.append(flow);
 const stages=[["Tokens","Split the text into chunks from a fixed vocabulary."],["Ids","Each token is replaced by its row number in the vocabulary."],["Vectors","Each id picks a row of the embedding table: a list of d numbers (here 10, shown as colours)."],["Transformer","N blocks of attention + MLP update every vector using the context (L09–L10). The toy skips this."],["Logits → softmax","The last position's vector becomes one score per vocabulary word, then probabilities."],["Sample","Pick one token, append it, repeat."]];
 const view=mk('<div style="margin-top:12px"></div>');L.append(view);const fig=mk('<div></div>');L.append(fig);
 let text="the cat sat on the",stage=4;
 const val=controls(R,[{id:"T",label:"Temperature",min:0.1,max:3,step:0.05,value:1,fmt:v=>v.toFixed(2)}],()=>{draw()});
 const btns=mk('<div class="row" style="margin-top:12px"><button class="btn pri">Sample next</button><button class="btn">Greedy next</button><button class="btn">Reset</button></div>');R.append(btns);
 const inp=mk('<label class="small" style="display:grid;gap:3px;margin-top:12px">Prompt<input type="text" spellcheck="false"></label>');R.append(inp);const ti=inp.querySelector("input");ti.value=text;ti.oninput=()=>{text=ti.value.toLowerCase();draw()};
 const out=readout(R,[["v","vocabulary size"],["n","tokens in prompt"],["top","most likely next"]]);
 const dist=()=>{const w=text.trim().split(/\s+/);const last=w[w.length-1];const row=M.idx[last]!=null?M.C[M.idx[last]]:M.vocab.map(()=>1);const logits=row.map(c=>Math.log(c+0.05));return {p:softmax(logits,val.T),last}};
 const r=rng(7);
 function draw(){const toks=text.trim().split(/\s+/).filter(Boolean);flow.innerHTML="";stages.forEach(([n,d],i)=>{const s=mk(`<div class="st ${i===stage?"on":""}"><b>${i+1}. ${esc(n)}</b><span class="small muted">${esc(d)}</span></div>`);s.onclick=()=>{stage=i;draw()};flow.append(s)});
  const chip=(t,i)=>`<span class="tok" style="background:color-mix(in srgb,${C3[i%5]} 22%,transparent)">${esc((i?" ":"")+t)}</span>`;
  let h="";if(stage===0)h=toks.map(chip).join("");else if(stage===1)h=toks.map((t,i)=>`<span style="display:inline-grid;text-align:center;margin:2px">${chip(t,i)}<span class="small mono">${M.idx[t]??"?"}</span></span>`).join("");
  else if(stage===2||stage===3)h=toks.map((t,i)=>`<div style="display:flex;gap:6px;align-items:center;margin:3px 0">${chip(t,i)}${hashVec(t).map(v=>`<span title="${v.toFixed(2)}" style="width:16px;height:16px;border-radius:3px;background:color-mix(in srgb,${v>0?"var(--accent)":"var(--coral)"} ${Math.round(Math.min(1,Math.abs(v)/2)*100)}%,var(--soft))"></span>`).join("")}</div>`).join("")+(stage===3?`<p class="note">In a real model each of these vectors would now pass through the transformer blocks and come out changed by its context. Only the last position's output vector is used to predict the next token.</p>`:"");
  else h=`<p class="note">Next-word probabilities after “${esc(toks[toks.length-1]||"")}”.</p>`;
  view.innerHTML=h;const {p}=dist();const order=p.map((v,i)=>[v,i]).sort((a,b)=>b[0]-a[0]).slice(0,10);
  fig.innerHTML="";if(stage>=4){figure(fig,"short",(W,H)=>barsSVG(W,H,order.map(([v,i],k)=>({label:M.vocab[i],value:v,hi:k===0})),{pct:true,title:"P(next word)"}))}
  out({v:M.vocab.length,n:toks.length,top:M.vocab[order[0][1]]+" · "+Math.round(order[0][0]*100)+"%"})}
 const pick=(greedy)=>{const {p}=dist();let k=0;if(greedy)k=p.indexOf(Math.max(...p));else{let u=r(),acc=0;for(k=0;k<p.length;k++){acc+=p[k];if(u<acc)break}k=Math.min(k,p.length-1)}text=(text.trim()+" "+M.vocab[k]);ti.value=text;stage=5;draw()};
 btns.children[0].onclick=()=>pick(false);btns.children[1].onclick=()=>pick(true);btns.children[2].onclick=()=>{text="the cat sat on the";ti.value=text;stage=4;draw()};draw()}];

/* ================================================================ L01 vectors and matrices */
LABS["L01"]=[root=>{const b=lab(root,"Drag two vectors: dot product, angle and projection","Drag either arrow tip. The dot product is the sum of coordinate products and also |a||b|cos θ. The dashed arrow is a's projection onto b's line.");
 const [L,R]=split(b);let A=[3,1],B=[1,2];const out=readout(R,[["dot","a · b"],["cos","cos θ"],["ang","angle θ"],["na","|a|"],["nb","|b|"],["pr","length of a along b"]]);
 R.append(mk('<p class="note">Try: make them perpendicular (dot = 0), then point b the opposite way (dot &lt; 0). Lengthen a: the dot product grows but cos θ doesn\'t.</p>'));
 let geo=null;const run=figure(L,"tall",(W,H)=>{const s=Math.min(W,H)/12,cx=W/2,cy=H/2;geo={s,cx,cy};const X=x=>cx+x*s,Y=y=>cy-y*s;let o=arrowDefs("aa","var(--accent)")+arrowDefs("ab","var(--coral)").replace('id="ab"','id="ab"')+arrowDefs("ap","var(--mute)").replace('id="ap"','id="ap"');
  for(let i=-6;i<=6;i++){o+=`<line x1="${X(i)}" x2="${X(i)}" y1="0" y2="${H}" stroke="var(--line)" ${i===0?'stroke-width="2"':""}/><line y1="${Y(i)}" y2="${Y(i)}" x1="0" x2="${W}" stroke="var(--line)" ${i===0?'stroke-width="2"':""}/>`}
  const d=A[0]*B[0]+A[1]*B[1],bb=B[0]*B[0]+B[1]*B[1]||1e-9;const P=[d/bb*B[0],d/bb*B[1]];
  o+=`<line x1="${X(-B[0]*6)}" y1="${Y(-B[1]*6)}" x2="${X(B[0]*6)}" y2="${Y(B[1]*6)}" stroke="var(--coral)" stroke-opacity=".25" stroke-dasharray="3 5"/>`;
  o+=`<line x1="${X(A[0])}" y1="${Y(A[1])}" x2="${X(P[0])}" y2="${Y(P[1])}" stroke="var(--mute)" stroke-dasharray="4 4"/>`;
  o+=`<line x1="${X(0)}" y1="${Y(0)}" x2="${X(P[0])}" y2="${Y(P[1])}" stroke="var(--mute)" stroke-width="5" stroke-opacity=".5"/>`;
  const ang=(v)=>Math.atan2(v[1],v[0]);const a1=ang(A),a2=ang(B);const rr=s*.9;o+=`<path d="M${X(0)+rr*Math.cos(a1)} ${Y(0)-rr*Math.sin(a1)} A ${rr} ${rr} 0 0 ${((a2-a1+2*Math.PI)%(2*Math.PI))<Math.PI?0:1} ${X(0)+rr*Math.cos(a2)} ${Y(0)-rr*Math.sin(a2)}" fill="none" stroke="var(--warn)" stroke-width="2"/>`;
  o+=`<line x1="${X(0)}" y1="${Y(0)}" x2="${X(A[0])}" y2="${Y(A[1])}" stroke="var(--accent)" stroke-width="3.5" marker-end="url(#aa)"/><line x1="${X(0)}" y1="${Y(0)}" x2="${X(B[0])}" y2="${Y(B[1])}" stroke="var(--coral)" stroke-width="3.5" marker-end="url(#ab)"/>`;
  o+=`<circle cx="${X(A[0])}" cy="${Y(A[1])}" r="12" fill="var(--accent)" fill-opacity=".18"/><circle cx="${X(B[0])}" cy="${Y(B[1])}" r="12" fill="var(--coral)" fill-opacity=".18"/><text x="${X(A[0])+10}" y="${Y(A[1])-10}">a (${A[0]}, ${A[1]})</text><text x="${X(B[0])+10}" y="${Y(B[1])-10}">b (${B[0]}, ${B[1]})</text>`;
  const na=Math.hypot(...A),nb=Math.hypot(...B),c=d/(na*nb||1e-9);out({dot:f(d,2),cos:f(c,3),ang:Math.round(Math.acos(clamp(c,-1,1))*180/Math.PI)+"°",na:f(na,2),nb:f(nb,2),pr:f(d/(nb||1e-9),2)});return o});
 let which=null;drag(lastSVG(L),(x,y,start)=>{if(!geo)return;const vx=Math.round((x-geo.cx)/geo.s*2)/2,vy=Math.round((geo.cy-y)/geo.s*2)/2;if(start){const da=Math.hypot(vx-A[0],vy-A[1]),db=Math.hypot(vx-B[0],vy-B[1]);which=da<=db?"A":"B"}const v=[clamp(vx,-5.5,5.5),clamp(vy,-5.5,5.5)];if(which==="A")A=v;else B=v;run()})},
root=>{const b=lab(root,"A 2 × 2 matrix moves the whole plane","The faint grid is the plane before; the bold grid is after y = Wx. The columns of W are where the basis vectors i and j land. The shaded square's area scales by |det W|.");
 const [L,R]=split(b);const P={identity:[1,0,0,1],"rotate 30°":[Math.cos(Math.PI/6),-Math.sin(Math.PI/6),Math.sin(Math.PI/6),Math.cos(Math.PI/6)],shear:[1,1,0,1],"stretch x":[2,0,0,1],reflect:[-1,0,0,1],"squash (det 0)":[1,2,0.5,1]};
 let sel=null;const val=controls(R,[{id:"p",type:"select",label:"Preset",value:"shear",options:Object.keys(P).map(k=>[k,k])},...["a","b","c","d"].map((k,i)=>({id:k,label:`W ${["row 1, col 1","row 1, col 2","row 2, col 1","row 2, col 2"][i]}`,min:-2,max:2,step:0.05,value:P.shear[i],fmt:v=>v.toFixed(2)}))],v=>{if(v.p!==sel){sel=v.p;const q=P[v.p];["a","b","c","d"].forEach((k,i)=>{v[k]=q[i];const inp=R.querySelectorAll("input[type=range]")[i];inp.value=q[i];inp.dispatchEvent(new Event("input"))})}run()});sel=val.p;
 const out=readout(R,[["det","det W = ad − bc"],["area","area of unit square after"]]);
 const run=figure(L,"tall",(W,H)=>{const s=Math.min(W,H)/9,cx=W/2,cy=H/2;const T=(x,y)=>[cx+(val.a*x+val.b*y)*s,cy-(val.c*x+val.d*y)*s];let o=arrowDefs("mi","var(--accent)")+arrowDefs("mj","var(--coral)");
  for(let i=-6;i<=6;i++){o+=`<line x1="${cx+i*s}" x2="${cx+i*s}" y1="0" y2="${H}" stroke="var(--line)"/><line y1="${cy-i*s}" y2="${cy-i*s}" x1="0" x2="${W}" stroke="var(--line)"/>`}
  for(let i=-6;i<=6;i++){const a=T(i,-6),b2=T(i,6),c=T(-6,i),d=T(6,i);o+=`<line x1="${a[0]}" y1="${a[1]}" x2="${b2[0]}" y2="${b2[1]}" stroke="var(--accent)" stroke-opacity="${i===0?.9:.35}"/><line x1="${c[0]}" y1="${c[1]}" x2="${d[0]}" y2="${d[1]}" stroke="var(--accent)" stroke-opacity="${i===0?.9:.35}"/>`}
  const q=[T(0,0),T(1,0),T(1,1),T(0,1)];o+=`<polygon points="${q.map(p=>p.join(",")).join(" ")}" fill="var(--lime)" fill-opacity=".35" stroke="var(--lime-ink)"/>`;
  const o0=T(0,0),i1=T(1,0),j1=T(0,1);o+=`<line x1="${o0[0]}" y1="${o0[1]}" x2="${i1[0]}" y2="${i1[1]}" stroke="var(--accent)" stroke-width="4" marker-end="url(#mi)"/><line x1="${o0[0]}" y1="${o0[1]}" x2="${j1[0]}" y2="${j1[1]}" stroke="var(--coral)" stroke-width="4" marker-end="url(#mj)"/><text x="${i1[0]+6}" y="${i1[1]-6}">Wi</text><text x="${j1[0]+6}" y="${j1[1]-6}">Wj</text>`;
  const det=val.a*val.d-val.b*val.c;out({det:f(det,2),area:f(Math.abs(det),2)+(det<0?" (flipped)":"")});return o})},
root=>{const b=lab(root,"Matmul shapes and cost","Type the shapes of A and B (comma-separated). The inner dimensions must match and disappear; leading dimensions of A are batch dimensions. The picture shows the core (m × n)(n × p) product.");
 const [L,R]=split(b);const val=controls(R,[{id:"a",type:"text",label:"Shape of A",value:"8, 128, 512"},{id:"b",type:"text",label:"Shape of B",value:"512, 2048"}],()=>run());
 const msg=mk('<p class="note"></p>');R.append(msg);const out=readout(R,[["shape","A @ B"],["flops","FLOPs ≈ 2·(batch·m)·n·p"]]);
 const parse=s=>s.split(/[,x×\s]+/).filter(Boolean).map(Number);
 const run=figure(L,"",(W,H)=>{const a=parse(val.a),bs=parse(val.b);if(a.length<2||bs.length!==2||a.concat(bs).some(v=>!(v>0))){msg.textContent="Use at least two positive numbers for A and exactly two for B.";out({shape:"–",flops:"–"});return ""}
  const m=a[a.length-2],n=a[a.length-1],n2=bs[0],p=bs[1];const ok=n===n2;const batch=a.slice(0,-2).reduce((x,y)=>x*y,1);
  msg.innerHTML=ok?`Inner dimensions match (${n} = ${n2}). Each output entry is a dot product of length ${n}.`:`<b style="color:var(--coral)">Mismatch:</b> A ends in ${n} but B starts with ${n2}. Transpose or reshape one of them.`;
  out({shape:ok?"("+[...a.slice(0,-1),p].join(", ")+")":"error",flops:ok?fmtBig(2*batch*m*n*p):"–"});
  const sc=Math.min((W-80)/(n+p+Math.max(n,p)*0.2),(H-60)/(m+n));const w=v=>Math.max(8,v*sc);const x0=30,y0=30;
  let o=`<rect x="${x0}" y="${y0+w(n)+14}" width="${w(n)}" height="${w(m)}" fill="color-mix(in srgb,var(--accent) 30%,transparent)" stroke="var(--accent)"/><text x="${x0}" y="${y0+w(n)+w(m)+30}">A: ${m} × ${n}</text>`;
  o+=`<rect x="${x0+w(n)+14}" y="${y0}" width="${w(p)}" height="${w(n2)}" fill="color-mix(in srgb,var(--coral) 30%,transparent)" stroke="var(--coral)"/><text x="${x0+w(n)+14}" y="${y0-8}">B: ${n2} × ${p}</text>`;
  if(ok)o+=`<rect x="${x0+w(n)+14}" y="${y0+w(n)+14}" width="${w(p)}" height="${w(m)}" fill="color-mix(in srgb,var(--lime) 45%,transparent)" stroke="var(--lime-ink)"/><text x="${x0+w(n)+18}" y="${y0+w(n)+w(m)+30}">C: ${m} × ${p}</text>`;return o})}];

/* ================================================================ L02 backprop */
LABS["L02"]=[root=>{const b=lab(root,"Backprop through L = (w·x + b − y)²","Each node shows its forward value (top) and its gradient ∂L/∂node (bottom, coral). Gradients flow right to left: each node multiplies the incoming gradient by its local derivative. Press the step button to move w and b downhill.");
 const [L,R]=split(b);const val=controls(R,[{id:"w",label:"w",min:-3,max:3,step:0.1,value:2,fmt:v=>v.toFixed(2)},{id:"x",label:"x",min:-3,max:3,step:0.1,value:3,fmt:v=>v.toFixed(2)},{id:"b",label:"b",min:-3,max:3,step:0.1,value:1,fmt:v=>v.toFixed(2)},{id:"y",label:"y (target)",min:-5,max:5,step:0.1,value:5,fmt:v=>v.toFixed(2)}],()=>run());
 const lr=controls(R,[{id:"eta",label:"Learning rate η",min:0.005,max:0.2,step:0.005,value:0.02,fmt:v=>v.toFixed(3)}],()=>{});
 const bt=mk('<div class="row" style="margin-top:10px"><button class="btn pri">Gradient step on w and b</button></div>');R.append(bt);const out=readout(R,[["L","loss L"],["gw","∂L/∂w"],["gb","∂L/∂b"]]);
 const set=(k,v)=>{const i=["w","x","b","y"].indexOf(k);const inp=R.querySelectorAll("input[type=range]")[i];inp.value=v;inp.dispatchEvent(new Event("input"))};
 bt.querySelector("button").onclick=()=>{const u=val.w*val.x,z=u+val.b,e=z-val.y;const ge=2*e;set("w",clamp(+(val.w-lr.eta*ge*val.x).toFixed(3),-3,3));set("b",clamp(+(val.b-lr.eta*ge).toFixed(3),-3,3))};
 const run=figure(L,"",(W,H)=>{const u=val.w*val.x,z=u+val.b,e=z-val.y,Lv=e*e;const gL=1,ge=2*e,gz=ge,gu=gz,gb=gz,gy=-ge,gw=gu*val.x,gx=gu*val.w;out({L:f(Lv,3),gw:f(gw,3),gb:f(gb,3)});
  const N=[["w",val.w,gw,0.08,0.2],["x",val.x,gx,0.08,0.55],["×",u,gu,0.3,0.37],["b",val.b,gb,0.3,0.75],["+",z,gz,0.5,0.5],["y",val.y,gy,0.5,0.85],["−",e,ge,0.7,0.6],["²  = L",Lv,gL,0.9,0.6]];
  const P=Object.fromEntries(N.map(n=>[n[0],[n[3]*W,n[4]*H]]));const E=[["w","×"],["x","×"],["×","+"],["b","+"],["+","−"],["y","−"],["−","²  = L"]];let o=arrowDefs("ga","var(--mute)");
  E.forEach(([a,c])=>{o+=`<line x1="${P[a][0]+30}" y1="${P[a][1]}" x2="${P[c][0]-34}" y2="${P[c][1]}" stroke="var(--mute)" stroke-width="1.5" marker-end="url(#ga)"/>`});
  N.forEach(([n,v,g])=>{const [x,y]=P[n];const op=n.length<=2&&!/[a-z]/.test(n);o+=`<rect x="${x-32}" y="${y-26}" width="64" height="52" rx="${op?26:10}" fill="var(--card)" stroke="${op?"var(--accent)":"var(--line)"}" stroke-width="2"/><text x="${x}" y="${y-30}" text-anchor="middle" font-size="12" fill="var(--mute)">${esc(n)}</text><text x="${x}" y="${y-3}" text-anchor="middle" font-weight="600">${f(v,2)}</text><text x="${x}" y="${y+17}" text-anchor="middle" font-size="12" fill="var(--coral)">${f(g,2)}</text>`});
  return o})},
root=>{const b=lab(root,"Gradient descent on a stretched bowl","f(x, y) = ½(x² + κ y²). κ is the condition number: how much steeper the bowl is across than along. Raise the learning rate until the path zig-zags, then past 2/κ, where it blows up. Click the picture to choose a new start.");
 const [L,R]=split(b);let start=[-4,2];const val=controls(R,[{id:"lr",label:"Learning rate η",min:0.01,max:1.2,step:0.01,value:0.15,fmt:v=>v.toFixed(2)},{id:"k",label:"Condition number κ",min:1,max:20,step:0.5,value:8,fmt:v=>v.toFixed(1)},{id:"n",label:"Steps",min:1,max:60,step:1,value:25}],()=>run());
 const out=readout(R,[["loss","final loss"],["lim","stable if η < 2/κ ="],["st","status"]]);let geo=null;
 const run=figure(L,"tall",(W,H)=>{const X=x=>W/2+x*W/11,Y=y=>H/2-y*H/7;geo={W,H};let o="";[0.5,2,5,10,20,40].forEach(c=>{const rx=Math.sqrt(2*c),ry=Math.sqrt(2*c/val.k);o+=`<ellipse cx="${X(0)}" cy="${Y(0)}" rx="${rx*W/11}" ry="${ry*H/7}" fill="none" stroke="var(--line)" stroke-width="1.5"/>`});
  let p=[...start];const pts=[p];for(let i=0;i<val.n;i++){p=[p[0]-val.lr*p[0],p[1]-val.lr*val.k*p[1]];pts.push(p);if(Math.abs(p[0])+Math.abs(p[1])>1e3)break}
  o+=`<path d="${path(pts.map(q=>[X(clamp(q[0],-50,50)),Y(clamp(q[1],-50,50))]))}" fill="none" stroke="var(--coral)" stroke-width="2"/>`+pts.map((q,i)=>`<circle cx="${X(clamp(q[0],-50,50))}" cy="${Y(clamp(q[1],-50,50))}" r="${i?3:6}" fill="${i?"var(--coral)":"var(--accent)"}"/>`).join("")+`<circle cx="${X(0)}" cy="${Y(0)}" r="5" fill="var(--lime-ink)"/>`;
  const last=pts[pts.length-1];const loss=0.5*(last[0]**2+val.k*last[1]**2);const lim=2/val.k;out({loss:Number.isFinite(loss)&&loss<1e6?f(loss,4):"∞",lim:f(lim,3),st:val.lr>=lim?"diverges":val.lr>lim*0.6?"zig-zags":"smooth"});return o});
 lastSVG(L).addEventListener("click",e=>{if(!geo)return;const [x,y]=ptr(lastSVG(L),e);start=[(x-geo.W/2)/(geo.W/11),(geo.H/2-y)/(geo.H/7)];run()})}];

/* ================================================================ L03 optimisers */
function racePaths(lr,lrA,steps,k){const f=(x,y)=>0.5*(x*x+k*y*y)+0.05*x**4/10;const g=(x,y)=>[x+0.02*x**3,k*y];const start=[-4.5,1.6];const out={};
 let p=[...start],pts=[p];for(let i=0;i<steps;i++){const gr=g(...p);p=[p[0]-lr*gr[0],p[1]-lr*gr[1]];pts.push(p)}out.GD=pts;
 p=[...start];let v=[0,0];pts=[p];for(let i=0;i<steps;i++){const gr=g(...p);v=[0.9*v[0]+gr[0],0.9*v[1]+gr[1]];p=[p[0]-lr*v[0],p[1]-lr*v[1]];pts.push(p)}out.Momentum=pts;
 p=[...start];let m=[0,0],s=[0,0];pts=[p];for(let t=1;t<=steps;t++){const gr=g(...p);m=m.map((q,i)=>0.9*q+0.1*gr[i]);s=s.map((q,i)=>0.999*q+0.001*gr[i]**2);const mh=m.map(q=>q/(1-0.9**t)),sh=s.map(q=>q/(1-0.999**t));p=p.map((q,i)=>q-lrA*mh[i]/(Math.sqrt(sh[i])+1e-8));pts.push(p)}out.Adam=pts;
 return {paths:out,f}}
LABS["L03"]=[root=>{const b=lab(root,"Optimiser race on a ravine","The bowl is 25× steeper across (y) than along (x). Plain gradient descent must keep its step small to avoid bouncing across, so it crawls along. Momentum builds speed along the floor; Adam rescales each coordinate so both move at about the same rate.");
 const [L,R]=split(b);const val=controls(R,[{id:"lr",label:"η for GD and momentum",min:0.005,max:0.085,step:0.005,value:0.035,fmt:v=>v.toFixed(3)},{id:"la",label:"η for Adam",min:0.02,max:0.6,step:0.02,value:0.2,fmt:v=>v.toFixed(2)},{id:"n",label:"Steps",min:5,max:150,step:5,value:40}],()=>{run();run2()});
 const out=readout(R,[["GD","GD final loss"],["Momentum","momentum"],["Adam","Adam"]]);const col={GD:"var(--mute)",Momentum:"var(--coral)",Adam:"var(--accent)"};
 const run=figure(L,"",(W,H)=>{const {paths,f:F}=racePaths(val.lr,val.la,val.n,25);const X=x=>W*(x+5.2)/10.4,Y=y=>H*(1.9-y)/3.8;let o="";const nx=52,ny=26;
  for(let i=0;i<nx;i++)for(let j=0;j<ny;j++){const x=-5.2+10.4*(i+0.5)/nx,y=1.9-3.8*(j+0.5)/ny;const v=Math.log1p(F(x,y));o+=`<rect x="${i*W/nx}" y="${j*H/ny}" width="${W/nx+0.5}" height="${H/ny+0.5}" fill="color-mix(in srgb,var(--accent) ${Math.round(clamp(v/4.2,0,1)*55)}%,var(--soft))"/>`}
  for(const [k,pts] of Object.entries(paths)){o+=`<path d="${path(pts.map(q=>[X(clamp(q[0],-6,6)),Y(clamp(q[1],-3,3))]))}" fill="none" stroke="${col[k]}" stroke-width="2.5"/>`;const e=pts[pts.length-1];o+=`<circle cx="${X(clamp(e[0],-6,6))}" cy="${Y(clamp(e[1],-3,3))}" r="5" fill="${col[k]}"/>`}
  o+=`<circle cx="${X(0)}" cy="${Y(0)}" r="6" fill="none" stroke="var(--ink)" stroke-width="2"/>`+Object.keys(col).map((k,i)=>`<text x="12" y="${20+i*18}" fill="${col[k]}" style="font-weight:600">${k}</text>`).join("");
  out(Object.fromEntries(Object.entries(paths).map(([k,p])=>{const e=p[p.length-1];const v=F(...e);return [k,v>1e4||!Number.isFinite(v)?"diverged":v.toExponential(1)]})));return o});
 const run2=figure(L,"short",(W,H)=>{const {paths,f:F}=racePaths(val.lr,val.la,val.n,25);return lineSVG(W,H,Object.entries(paths).map(([k,p])=>({label:k,color:col[k],pts:p.map((q,i)=>[i,Math.log10(Math.max(1e-8,F(...q)))])})),{y0:-8,y1:2,xl:"step",yl:"log₁₀ loss",fy:v=>v.toFixed(0)}).s})},
root=>{const b=lab(root,"Learning-rate schedules","Warmup ramps the rate up from zero; the decay brings it down so training settles. Compare cosine, linear and warmup–stable–decay (WSD), which stays flat and decays only at the end.");
 const [L,R]=split(b);const val=controls(R,[{id:"s",type:"select",label:"Schedule",value:"cosine",options:[["cosine","Warmup + cosine"],["linear","Warmup + linear"],["wsd","Warmup–stable–decay"],["const","Constant (no warmup)"]]},{id:"peak",label:"Peak rate",min:1e-4,max:1e-3,step:1e-5,value:3e-4,fmt:v=>v.toExponential(1)},{id:"w",label:"Warmup steps",min:0,max:5000,step:100,value:2000},{id:"T",label:"Total steps",min:10000,max:100000,step:1000,value:50000},{id:"mr",label:"Final rate ÷ peak",min:0,max:0.5,step:0.01,value:0.1,fmt:v=>v.toFixed(2)}],()=>run());
 const out=readout(R,[["mid","rate at the halfway point"],["area","average rate"]]);
 const lrAt=(t,v)=>{const lo=v.peak*v.mr;if(v.s==="const")return v.peak;if(t<v.w)return v.peak*t/v.w;const fr=Math.min(1,(t-v.w)/Math.max(1,v.T-v.w));if(v.s==="cosine")return lo+0.5*(v.peak-lo)*(1+Math.cos(Math.PI*fr));if(v.s==="linear")return v.peak-(v.peak-lo)*fr;const d0=0.8;return fr<d0?v.peak:v.peak-(v.peak-lo)*(fr-d0)/(1-d0)};
 const run=figure(L,"",(W,H)=>{const pts=[];for(let i=0;i<=300;i++){const t=val.T*i/300;pts.push([t,lrAt(t,val)])}out({mid:lrAt(val.T/2,val).toExponential(2),area:(pts.reduce((s,p)=>s+p[1],0)/pts.length).toExponential(2)});
  return lineSVG(W,H,[{pts,label:val.s}],{y0:0,y1:1.05e-3,xl:"step",yl:"learning rate",fx:v=>fmtBig(v),fy:v=>v.toExponential(0)}).s})}];

/* ================================================================ L04 probability and information */
LABS["L04"]=[root=>{const b=lab(root,"Logits → softmax → loss","The model scored six candidates for the next token after “The cat sat on the”. Move the logits and the temperature. Pick which token really came next to see the loss. Only gaps between logits matter.");
 const toks=[" mat"," floor"," sofa"," roof"," moon"," keyboard"];const init=[3,2,1.6,0.8,-0.5,-2];const [L,R]=split(b);
 const val=controls(R,[{id:"T",label:"Temperature T",min:0.1,max:4,step:0.05,value:1,fmt:v=>v.toFixed(2)},{id:"y",type:"select",label:"Actual next token",value:"1",options:toks.map((t,i)=>[String(i),t])},...toks.map((t,i)=>({id:"z"+i,label:`logit for “${t.trim()}”`,min:-4,max:6,step:0.1,value:init[i],fmt:v=>v.toFixed(1)}))],()=>run());
 const out=readout(R,[["p","p(actual)"],["ce","loss −ln p (nats)"],["H","entropy (bits)"],["ppl","2^entropy: effective choices"]]);
 const run=figure(L,"",(W,H)=>{const z=toks.map((_,i)=>val["z"+i]);const p=softmax(z,val.T);const y=+val.y;const Hb=-sum(p.map(q=>q>0?q*Math.log2(q):0));out({p:f(p[y],3),ce:f(-Math.log(p[y]),3),H:f(Hb,2),ppl:f(2**Hb,2)});
  return barsSVG(W,H,toks.map((t,i)=>({label:t.trim(),value:p[i],hi:i===y})),{pct:true,max:1,title:`softmax(z / ${val.T.toFixed(2)})`})})},
root=>{const b=lab(root,"Cross-entropy = entropy + KL","P is the truth, Q the model. Entropy H(P) is the unavoidable surprise; KL(P‖Q) is the extra surprise from using the wrong model. Make Q match P and KL drops to zero. Notice KL(P‖Q) ≠ KL(Q‖P).");
 const [L,R]=split(b);const ws=[[5,3,1.5,0.5],[2,2,2,2]];const val=controls(R,[...[0,1,2,3].map(i=>({id:"p"+i,label:`P weight ${i+1}`,min:0.05,max:5,step:0.05,value:ws[0][i],fmt:v=>v.toFixed(2)})),...[0,1,2,3].map(i=>({id:"q"+i,label:`Q weight ${i+1}`,min:0.05,max:5,step:0.05,value:ws[1][i],fmt:v=>v.toFixed(2)}))],()=>run());
 const out=readout(R,[["H","H(P)"],["CE","H(P, Q)"],["kl","KL(P‖Q)"],["kr","KL(Q‖P)"]]);
 const run=figure(L,"",(W,H)=>{const nrm=a=>{const s=sum(a);return a.map(x=>x/s)};const P=nrm([0,1,2,3].map(i=>val["p"+i])),Q=nrm([0,1,2,3].map(i=>val["q"+i]));const Hp=-sum(P.map(x=>x*Math.log(x))),CE=-sum(P.map((x,i)=>x*Math.log(Q[i]))),KL=CE-Hp,KR=sum(Q.map((x,i)=>x*Math.log(x/P[i])));
  out({H:f(Hp,3)+" nats",CE:f(CE,3),kl:f(KL,3),kr:f(KR,3)});const m={l:38,r:10,t:22,b:28};const bw=(W-m.l-m.r)/4;const Y=v=>H-m.b-(H-m.t-m.b)*v;let o=`<text x="${m.l}" y="14" font-size="12" font-weight="600">P (green) vs Q (coral)</text>`;
  for(let i=0;i<=4;i++){o+=`<line x1="${m.l}" x2="${W-m.r}" y1="${Y(i/4)}" y2="${Y(i/4)}" stroke="var(--line)"/><text x="${m.l-6}" y="${Y(i/4)+4}" text-anchor="end" font-size="11">${i*25}%</text>`}
  P.forEach((v,i)=>{const x=m.l+i*bw;o+=`<rect x="${x+bw*.12}" y="${Y(v)}" width="${bw*.36}" height="${H-m.b-Y(v)}" fill="var(--accent)" rx="2"/><rect x="${x+bw*.52}" y="${Y(Q[i])}" width="${bw*.36}" height="${H-m.b-Y(Q[i])}" fill="var(--coral)" rx="2"/><text x="${x+bw/2}" y="${H-m.b+16}" text-anchor="middle" font-size="11">outcome ${i+1}</text>`});return o})}];
