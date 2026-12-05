/* The app: course data, progress, quizzes, views and routing. */
"use strict";
/* ================================================================ course data, state, persistence */
let COURSE=null,BYID={},QBYID={},TRACKS={};
const FRESH=()=>({v:1,updated:0,attempts:[],hist:{},practicals:{},read:{}});
let S=FRESH();
const PREF_KEY="learnlab-prefs";
function pref(k,v){let p={};try{p=JSON.parse(localStorage.getItem(PREF_KEY)||"{}")||{}}catch(e){}if(v===undefined)return p[k];p[k]=v;try{localStorage.setItem(PREF_KEY,JSON.stringify(p))}catch(e){}}
function loadLocal(){try{const s=JSON.parse(localStorage.getItem("statsnuke-learn")||"null");if(s&&s.v===1)return s}catch(e){}return null}
function saveLocal(){try{localStorage.setItem("statsnuke-learn",JSON.stringify(S))}catch(e){}}
let DBREF=null,writing=Promise.resolve(),saveTimer=null;
function save(){S.updated=Date.now();saveLocal();renderChrome();if(!DBREF)return;clearTimeout(saveTimer);saveTimer=setTimeout(()=>{const body=JSON.parse(JSON.stringify(S));writing=writing.then(()=>DBREF.set(body)).then(()=>setSync("Saved to your account")).catch(()=>setSync("Saved on this device only"))},700)}
const setSync=t=>{$("#sync").textContent=t};
async function connect(){if(!window.claude?.use)return;try{const [db,user]=await Promise.all([claude.use("db"),claude.use("user")]);const uid=await user?.id?.();if(!db||!uid)return;
 const ref=db.doc("data/users/"+uid+"/progress");const snap=await ref.get();const remote=snap.exists?snap.data():null;DBREF=ref;
 if(remote&&remote.v===1&&(remote.updated||0)>=(S.updated||0)){S=JSON.parse(JSON.stringify(remote));saveLocal();route()}else if(S.updated){await ref.set(JSON.parse(JSON.stringify(S)))}
 setSync("Saved to your account")}catch(e){setSync("Saving on this device")}}

/* ---- grading (mirrors quiz.py) */
function parseNumber(t){let s=String(t).trim().replace(/,/g,"").replace(/−/g,"-");if(!s)return NaN;if(s.endsWith("%"))return parseFloat(s)/100;if(s.includes("/")){const [a,b]=s.split("/").map(Number);return a/b}return Number(s)}
function grade(q,resp){if(q.type==="mcq")return resp===q.answer?1:0;
 if(q.type==="multi"){const r=new Set(resp||[]),A=new Set(q.answer);let hits=0,fp=0;r.forEach(x=>A.has(x)?hits++:fp++);return Math.max(0,(hits-fp)/A.size)}
 if(q.type==="numeric"){const x=parseNumber(resp);if(!Number.isFinite(x))return 0;const tol=Math.max(q.tolerance||0,(q.rel_tolerance||0)*Math.abs(q.answer));return Math.abs(x-q.answer)<=tol+1e-12?1:0}
 return {0:0,1:0.5,2:1}[resp]??0}
const correctText=q=>q.type==="mcq"?`${q.answer}) ${q.options[LETTERS.indexOf(q.answer)]}`:q.type==="multi"?q.answer.map(a=>`${a}) ${q.options[LETTERS.indexOf(a)]}`).join("; "):q.type==="numeric"?`${q.answer} (± ${Math.max(q.tolerance||0,(q.rel_tolerance||0)*Math.abs(q.answer))})`:q.answer;
function record(module,mode,qs,pq){let pts=0,mx=0;qs.forEach(q=>{if(q.id in pq){pts+=q.difficulty*pq[q.id];mx+=q.difficulty}});
 S.attempts.push({t:Date.now(),module,mode,score:pts,max:mx,pq});if(S.attempts.length>900)S.attempts=S.attempts.slice(-900);
 for(const [id,c] of Object.entries(pq)){const h=S.hist[id]||(S.hist[id]={box:1,seen:0,credit_sum:0,last:0});h.seen++;h.credit_sum=Math.round((h.credit_sum+c)*1000)/1000;h.box=c>=0.999?Math.min(5,h.box+1):1;h.last=Date.now()}save();return mx?100*pts/mx:0}
function status(mid){const m=BYID[mid];const n=m.questions.length;let best=null,latest=null,tries=0;
 for(const a of S.attempts){if(a.module!==mid)continue;tries++;const p=a.max?100*a.score/a.max:0;latest=p;if(Object.keys(a.pq).length/n>=COURSE.minCoverage)best=best==null?p:Math.max(best,p)}
 const prac=m.exercise?(S.practicals[mid]??null):"n/a";const mastered=best!=null&&best>=COURSE.mastery&&(prac===true||prac==="n/a");return {best,latest,tries,prac,mastered,read:!!S.read[mid]}}
const modsOf=t=>t&&t!=="all"?COURSE.modules.filter(m=>m.track===t):COURSE.modules;
function courseScore(t){const st=modsOf(t).map(m=>status(m.id));if(!st.length)return 0;const quiz=st.reduce((s,x)=>s+(x.best||0),0)/st.length;const wp=st.filter(x=>x.prac!=="n/a");const prac=wp.length?100*wp.filter(x=>x.prac===true).length/wp.length:0;return wp.length?0.7*quiz+0.3*prac:quiz}
function tagAcc(t){const out={};for(const m of modsOf(t))for(const q of m.questions){const h=S.hist[q.id];if(!h||!h.seen)continue;for(const tag of q.tags||[]){out[tag]=out[tag]||[0,0];out[tag][0]+=h.credit_sum;out[tag][1]+=h.seen}}return Object.entries(out).filter(([,v])=>v[1]>=2).map(([k,v])=>[k,v[0]/v[1],v[1]]).sort((a,b)=>a[1]-b[1])}
const nextModule=t=>modsOf(t).find(m=>!status(m.id).mastered);
function curTrack(){const m=location.hash.match(/^#m-([A-Z]?\d\d)/);if(m&&BYID[m[1]])return BYID[m[1]].track;return pref("track")||COURSE.tracks[0].code}

/* ================================================================ rendering: chrome */
function ringSVG(p,mast){const r=10,c=2*Math.PI*r,v=p==null?0:clamp(p/100,0,1);return `<svg class="ring" viewBox="0 0 26 26"><circle cx="13" cy="13" r="${r}" fill="none" stroke="var(--line)" stroke-width="3"/>${v>0||mast?`<circle cx="13" cy="13" r="${r}" fill="${mast?"color-mix(in srgb,var(--lime) 35%,transparent)":"none"}" stroke="${mast?"var(--lime-ink)":"var(--accent)"}" stroke-width="3" stroke-dasharray="${c*v} ${c}" transform="rotate(-90 13 13)" stroke-linecap="round"/>`:""}</svg>`}
function trackSwitch(cur,cls){return `<div class="seg ${cls||""}" role="tablist">${COURSE.tracks.map(t=>`<button type="button" data-track="${t.code}" class="${t.code===cur?"on":""}" role="tab" aria-selected="${t.code===cur}">${esc(t.short)}</button>`).join("")}</div>`}
function renderChrome(){if(!COURSE)return;$("#scoreChip").textContent="Score "+courseScore("all").toFixed(1);
 const cur=(location.hash.match(/^#m-([A-Z]?\d\d)/)||[])[1];const t=curTrack();const T=TRACKS[t];
 $("#rail").innerHTML=trackSwitch(t,"railseg")+`<p class="small muted" style="margin:10px 8px 0">${esc(T.name)} · score ${courseScore(t).toFixed(1)}</p>`+T.parts.map(p=>`<h4>${esc(p.label)} · ${esc(p.name)}</h4>`+p.modules.map(id=>{const m=BYID[id],s=status(id);return `<a href="#m-${id}" class="${cur===id?"on":""}">${ringSVG(s.best,s.mastered)}<span><span class="muted">${id}</span> ${esc(m.title)}</span></a>`}).join("")).join("");
 $("#rail").querySelectorAll("[data-track]").forEach(b=>b.onclick=()=>{pref("track",b.dataset.track);renderChrome()})}

/* ---- maps: one picture per track, every module a ring that fills with its best score */
function nodeSVG(x,y,R,id,dark){const st=status(id);const v=st.best==null?0:clamp(st.best/100,0,1);const c=2*Math.PI*(R+3);
 return `<a href="#m-${id}"><circle cx="${x}" cy="${y}" r="${R+5}" fill="rgba(0,0,0,.22)"/><circle cx="${x}" cy="${y}" r="${R}" fill="${st.mastered?"#c6f432":"#f3f8f4"}"/>${v>0?`<circle cx="${x}" cy="${y}" r="${R+3}" fill="none" stroke="#c6f432" stroke-width="3.5" stroke-dasharray="${c*v} ${c}" transform="rotate(-90 ${x} ${y})" stroke-linecap="round"/>`:""}<text x="${x}" y="${y+R*.3}" text-anchor="middle" font-size="${R*(id.length>2?.66:.8)}" style="font-family:'Barlow Condensed';font-weight:700;fill:#0b3a28;stroke:none">${id}</text><title>${esc(BYID[id].title)}</title></a>`}
const lbl=(x,y,t,a="middle")=>`<text x="${x}" y="${y}" text-anchor="${a}" font-size="12" fill="#cfe2d7" style="stroke:none;font-weight:600">${esc(t)}</text>`;
function mapPitch(W,H,parts){let s=`<rect width="${W}" height="${H}" fill="#0e5a40"/>`;for(let i=0;i<8;i++)s+=`<rect x="${i*W/8}" width="${W/16}" height="${H}" fill="#0c5039"/>`;
 const lx=W*.05,rx=W*.95,ty=H*.08,by=H*.92;s+=`<g fill="none" stroke="rgba(243,248,244,.55)" stroke-width="2"><rect x="${lx}" y="${ty}" width="${rx-lx}" height="${by-ty}"/><line x1="${W/2}" y1="${ty}" x2="${W/2}" y2="${by}"/><circle cx="${W/2}" cy="${H/2}" r="${Math.min(W,H)*.12}"/><rect x="${lx}" y="${H*.3}" width="${W*.09}" height="${H*.4}"/><rect x="${rx-W*.09}" y="${H*.3}" width="${W*.09}" height="${H*.4}"/></g>`;
 const R=Math.max(13,Math.min(24,W/28));parts.forEach((p,li)=>{const x=lx+(rx-lx)*(li+0.5)/parts.length;s+=lbl(x,ty+16,p.label);p.modules.forEach((id,k)=>{const y=ty+34+(by-ty-48)*(k+0.5)/p.modules.length;s+=nodeSVG(x,y,R,id)})});return s}
function mapNetwork(W,H,parts){let s=`<rect width="${W}" height="${H}" fill="#0c3b2e"/>`;for(let x=0;x<W;x+=24)for(let y=0;y<H;y+=24)s+=`<circle cx="${x}" cy="${y}" r="1" fill="rgba(243,248,244,.12)"/>`;
 const lx=W*.09,rx=W*.91,ty=H*.14,by=H*.92;const R=Math.max(13,Math.min(22,W/30));const pos=parts.map((p,li)=>{const x=parts.length>1?lx+(rx-lx)*li/(parts.length-1):W/2;return p.modules.map((id,k)=>[x,ty+(by-ty)*(k+0.5)/p.modules.length,id])});
 for(let i=0;i+1<pos.length;i++)for(const a of pos[i])for(const b of pos[i+1]){const done=status(a[2]).mastered&&status(b[2]).mastered;s+=`<line x1="${a[0]}" y1="${a[1]}" x2="${b[0]}" y2="${b[1]}" stroke="${done?"#c6f432":"rgba(243,248,244,.22)"}" stroke-width="${done?2:1.2}"/>`}
 parts.forEach((p,i)=>s+=lbl(pos[i][0][0],ty-R-12,p.label));pos.flat().forEach(([x,y,id])=>s+=nodeSVG(x,y,R,id));return s}
function mapLoop(W,H,parts){let s=`<rect width="${W}" height="${H}" fill="#0c3b2e"/>`;const ids=parts.flatMap(p=>p.modules);const cx=W/2,cy=H/2+6,rx=Math.min(W*.4,W/2-34),ry=Math.min(H*.36,H/2-36);const R=Math.max(13,Math.min(22,W/30));
 s+=`<defs><marker id="arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" fill="rgba(243,248,244,.6)"/></marker></defs>`;
 s+=`<ellipse cx="${cx}" cy="${cy}" rx="${rx}" ry="${ry}" fill="none" stroke="rgba(243,248,244,.25)" stroke-width="2" stroke-dasharray="6 8"/>`;
 const pts=ids.map((id,k)=>{const a=-Math.PI/2+2*Math.PI*k/ids.length;return [cx+rx*Math.cos(a),cy+ry*Math.sin(a),id]});
 pts.forEach((p,k)=>{const q=pts[(k+1)%pts.length];const mx=(p[0]+q[0])/2,my=(p[1]+q[1])/2;const a=Math.atan2(q[1]-p[1],q[0]-p[0]);s+=`<path d="M${mx-6*Math.cos(a)} ${my-6*Math.sin(a)}L${mx+6*Math.cos(a)} ${my+6*Math.sin(a)}" stroke="rgba(243,248,244,.6)" stroke-width="2" marker-end="url(#arr)"/>`});
 s+=`<text x="${cx}" y="${cy-8}" text-anchor="middle" style="font-family:'Barlow Condensed';font-weight:700;font-size:${Math.max(18,Math.min(30,W/16))}px;fill:#c6f432;stroke:none">observe → think → act</text><text x="${cx}" y="${cy+16}" text-anchor="middle" font-size="12" fill="#cfe2d7" style="stroke:none">the agent loop, one module per step</text>`;
 pts.forEach(([x,y,id])=>s+=nodeSVG(x,y,R,id));return s}
const MAPS={pitch:mapPitch,network:mapNetwork,loop:mapLoop};

/* ---- home */
function viewHome(main){const t=pref("track")||COURSE.tracks[0].code;const T=TRACKS[t];const st=modsOf(t).map(m=>({m,s:status(m.id)}));const mastered=st.filter(x=>x.s.mastered).length;const nxt=nextModule(t);const due=Object.values(S.hist).filter(h=>h.box<=2).length;const weak=tagAcc(t).slice(0,5);
 main.innerHTML=`<section class="band"><div class="grid2"><div><p class="eyebrow">Three tracks · ${COURSE.modules.length} modules · ${COURSE.modules.reduce((a,m)=>a+m.questions.length,0)} questions</p><h1>Learn it by playing with it</h1><p>Every lesson has interactive figures you can poke. Read, play, then pass the quiz. A module is mastered at ≥ ${COURSE.mastery}% on a full quiz (plus its practical, where there is one).</p>
 ${trackSwitch(t,"bandseg")}
 <div class="stats"><div class="stat"><b>${courseScore(t).toFixed(1)}</b><span>${esc(T.short)} score / 100</span></div><div class="stat"><b>${mastered}/${st.length}</b><span>modules mastered</span></div><div class="stat"><b>${due}</b><span>questions due for review</span></div></div>
 <div class="row" style="margin-top:16px">${nxt?`<a class="btn lime" href="#m-${nxt.id}">Continue: ${nxt.id} ${esc(nxt.title)}</a>`:`<a class="btn lime" href="#exam">Take the ${esc(T.short)} exam</a>`}${due?`<a class="btn ghost" href="#review">Review ${due}</a>`:""}</div></div>
 <div><div class="pitchfig" id="pitch"><svg></svg></div><p class="small" style="color:#cfe2d7;margin:8px 2px 0">${esc(T.blurb)}</p></div></div></section>
 <div class="tracks">${COURSE.tracks.map(tr=>{const ss=modsOf(tr.code).map(m=>status(m.id));const d=ss.filter(x=>x.mastered).length;return `<button type="button" class="tcard ${tr.code===t?"on":""}" data-track="${tr.code}"><span class="tk">${esc(tr.short)}</span><b>${esc(tr.name)}</b><span class="small muted">${ss.length} modules · ${d} mastered · score ${courseScore(tr.code).toFixed(0)}</span><span class="tbar"><i style="width:${100*d/ss.length}%"></i></span></button>`}).join("")}</div>
 <div class="grid2"><div class="panel"><h3>${esc(T.short)} parts</h3>${T.parts.map(p=>{const ss=p.modules.map(id=>status(id));const done=ss.filter(x=>x.mastered).length;return `<div class="bars"><div class="r" style="grid-template-columns:minmax(0,1fr) 7em 3em"><a href="#m-${p.modules[0]}" style="color:inherit;text-decoration:none"><b>${esc(p.label)}</b> ${esc(p.name)}</a><div class="t"><div class="f" style="width:${100*done/p.modules.length}%"></div></div><span class="v">${done}/${p.modules.length}</span></div></div>`}).join("")}</div>
 <div class="panel"><h3>Weakest topics</h3>${weak.length?`<div class="bars">${weak.map(([tg,a])=>`<div class="r"><span>${esc(tg)}</span><div class="t"><div class="f" style="width:${100*a}%;background:var(--coral)"></div></div><span class="v">${Math.round(100*a)}%</span></div>`).join("")}</div><p class="note">From ${weak.reduce((s,x)=>s+x[2],0)} answers in this track. Review brings these back first.</p>`:'<p class="muted">Answer a few quizzes in this track and your weakest topics show up here.</p>'}</div></div>`;
 main.querySelectorAll("[data-track]").forEach(b=>b.onclick=()=>{pref("track",b.dataset.track);route()});
 const box=$("#pitch"),svg=box.querySelector("svg");const draw=()=>{const W=box.clientWidth,H=box.clientHeight;if(W<10)return;svg.setAttribute("viewBox",`0 0 ${W} ${H}`);svg.innerHTML=MAPS[T.map](W,H,T.parts)};new ResizeObserver(draw).observe(box)}

/* ---- markdown with math and inline figures */
function renderMarkdown(md,mod){const maths=[];let t=md.replace(/^[ \t]*<!--\s*viz\s+([A-Z]?\d\d)(?:\/(\d+))?\s*-->[ \t]*$/gm,(_,id,n)=>`\n<div class="vizslot" data-id="${id}" data-n="${n||0}"></div>\n`)
  .replace(/\$\$([\s\S]+?)\$\$/g,(_,m)=>{maths.push("$$"+m+"$$");return `@@M${maths.length-1}@@`}).replace(/\$([^$\n]+?)\$/g,(_,m)=>{maths.push("$"+m+"$");return `@@M${maths.length-1}@@`});
 let html=window.marked?marked.parse(t):"<pre>"+esc(t)+"</pre>";html=html.replace(/@@M(\d+)@@/g,(_,i)=>esc(maths[+i]));
 const d=document.createElement("div");d.innerHTML=html;
 d.querySelectorAll("table").forEach(tb=>{const w=document.createElement("div");w.className="tw";tb.replaceWith(w);w.append(tb)});
 d.querySelectorAll("a[href]").forEach(a=>{const h=a.getAttribute("href");const m=h.match(/^(\d\d)-[\w-]+\.md/);if(m&&mod.track==="S")a.setAttribute("href","#m-"+m[1]);else if(m)a.setAttribute("href","#m-"+mod.track+m[1]);else if(!/^(https?:|#)/.test(h))a.setAttribute("href",REPO+new URL(h,"https://x/"+mod.dir).pathname.slice(1));if(/^https?:/.test(a.getAttribute("href"))){a.target="_blank";a.rel="noopener"}});
 d.querySelectorAll("code").forEach(c=>{if(c.parentElement.tagName==="PRE")return;const m=c.textContent.match(/^((?:src\/fplh|docs\/learn)\/[\w/.-]+\.py)(?::(\d+))?/);if(m){const a=document.createElement("a");a.href=REPO+m[1]+(m[2]?"#L"+m[2]:"");a.target="_blank";a.rel="noopener";c.replaceWith(a);a.append(c)}});
 return d}

/* ---- module view */
function viewModule(main,id,tab){const m=BYID[id];if(!m){main.innerHTML='<div class="empty">No such module.</div>';return}const s=status(id);const T=TRACKS[m.track];
 const labs=LABS[id]||[];const tabs=[["lesson","Lesson"],["lab",`Lab${labs.length>1?"s · "+labs.length:""}`],["quiz",`Quiz · ${m.questions.length}`],["practical","Practical"]];
 const ids=modsOf(m.track).map(x=>x.id);const k=ids.indexOf(id);const prev=ids[k-1],next=ids[k+1];
 main.innerHTML=`<p class="small muted" style="margin:0">${esc(T.short)} · ${esc(m.partLabel)} ${esc(m.partName)} · Module ${m.id}</p><h1 style="font-size:clamp(34px,4.5vw,48px);margin:2px 0 8px">${esc(m.title)}</h1>
 <div class="row small">${s.read?'<span class="tag ok">read</span>':'<span class="tag">not read</span>'}<span class="tag ${s.best!=null&&s.best>=COURSE.mastery?"ok":""}">best quiz ${pct(s.best)}</span><span class="tag ${s.prac===true?"ok":s.prac===false?"bad":""}">practical ${s.prac==="n/a"?"n/a":s.prac===true?"passes":s.prac===false?"failing":"not run"}</span>${s.mastered?'<span class="tag ok">mastered</span>':""}</div>
 <nav class="tabs">${tabs.map(([k,n])=>`<a href="#m-${id}${k==="lesson"?"":"-"+k}" class="${tab===k?"on":""}">${n}</a>`).join("")}</nav><div id="tabBody"></div>
 <div class="pager">${prev?`<a class="btn" href="#m-${prev}">← ${prev} ${esc(BYID[prev].title)}</a>`:"<span></span>"}${next?`<a class="btn" href="#m-${next}">${next} ${esc(BYID[next].title)} →</a>`:""}</div>`;
 const body=$("#tabBody");
 if(tab==="lesson"){const d=renderMarkdown(m.md,m);d.className="lesson";body.append(d);d.querySelectorAll(".vizslot").forEach(mountLazy);
  const done=mk(`<div class="row" style="margin-top:28px"><button class="btn ${s.read?"":"pri"}">${s.read?"Marked as read ✓":"Mark as read"}</button>${labs.length?`<a class="btn" href="#m-${id}-lab">All labs</a>`:""}<a class="btn lime" href="#m-${id}-quiz">Take the quiz</a></div>`);body.append(done);
  done.querySelector("button").onclick=()=>{S.read[id]=!S.read[id];save();route()};
  const typeset=()=>{if(window.MathJax?.typesetPromise)MathJax.typesetPromise([d]).catch(()=>{});else setTimeout(typeset,400)};typeset();return}
 if(tab==="lab"){if(!labs.length)body.innerHTML='<div class="empty">No lab for this module.</div>';labs.forEach((fn,n)=>{const slot=document.createElement("div");body.append(slot);mountLab(slot,id,n)});return}
 if(tab==="practical"){viewPractical(body,m,s);return}
 quizIntro(body,m,s)}
function viewPractical(body,m,s){if(!m.exercise){body.innerHTML='<div class="empty">This module has no coding practical. Its quiz alone decides mastery.</div>';return}
 const cmd=`uv run python ${m.exercise}`;const sol=m.exercise.replace(/\/([^/]+)$/,"/solutions/$1");body.innerHTML=`<div class="panel" style="max-width:780px"><h3>Write the code, then check it</h3><p>The practical is a Python file of small tasks. Each prints <code>PASS</code>, <code>TODO</code> or <code>FAIL</code>; it passes when every task passes. Run it from the repository root:</p>
 <div class="cmd"><code>${esc(cmd)}</code><button class="btn" id="cp">Copy</button></div><p>Then record the result with the official checker:</p><div class="cmd"><code>uv run python docs/learn/quiz.py practicals --module ${m.id}</code></div>
 <p class="small muted">The page can't run Python, so tell it how your run went. The reference solution is <a href="${REPO+sol}" target="_blank" rel="noopener"><code>${esc(sol)}</code></a>; try first.</p>
 <div class="row"><button class="btn ${s.prac===true?"pri":""}" id="pp">All tasks pass</button><button class="btn" id="pf">Still failing</button><button class="btn" id="pc">Clear</button></div></div>`;
 $("#cp").onclick=e=>{navigator.clipboard?.writeText(cmd).then(()=>e.target.textContent="Copied",()=>e.target.textContent="Select and copy")};
 $("#pp").onclick=()=>{S.practicals[m.id]=true;save();route()};$("#pf").onclick=()=>{S.practicals[m.id]=false;save();route()};$("#pc").onclick=()=>{delete S.practicals[m.id];save();route()}}
const shuffle=a=>a.map(x=>[Math.random(),x]).sort((p,q)=>p[0]-q[0]).map(x=>x[1]);
function quizIntro(body,m,s){const n=m.questions.length;const hist=S.attempts.filter(a=>a.module===m.id).slice(-5).reverse();
 body.innerHTML=`<div class="grid2"><div class="panel"><h3>${n} questions · weighted by difficulty</h3><p>Multiple choice, select-all, compute-by-hand and explain-why. You get the answer and the reasoning after each one. Mastery needs ≥ ${COURSE.mastery}% on an attempt covering at least ${Math.round(COURSE.minCoverage*100)}% of the bank.</p>
 <div class="row"><button class="btn pri" id="qFull">Full quiz (${n})</button><button class="btn" id="qQuick">Quick 5 (practice)</button><button class="btn" id="qMiss">Only what I missed</button></div></div>
 <div class="panel"><h3>Your attempts</h3>${hist.length?hist.map(a=>`<div class="histrow"><span>${new Date(a.t).toLocaleDateString()}</span><span>${a.mode}</span><span class="muted">${Object.keys(a.pq).length} questions</span><b class="kv">${pct(a.max?100*a.score/a.max:0)}</b></div>`).join(""):'<p class="muted">No attempts yet.</p>'}</div></div>`;
 $("#qFull").onclick=()=>runQuiz(body,m.id,shuffle(m.questions),"quiz");$("#qQuick").onclick=()=>runQuiz(body,m.id,shuffle(m.questions).slice(0,5),"quiz");
 $("#qMiss").onclick=()=>{const miss=m.questions.filter(q=>S.hist[q.id]&&S.hist[q.id].box<=1);if(!miss.length){$("#qMiss").textContent="Nothing missed yet";return}runQuiz(body,m.id,shuffle(miss),"quiz")}}

/* ---- the quiz runner */
let SAMPLE=null;
const TUTOR={S:"the maths and ML behind a football (FPL) forecasting system; use a concrete football example",L:"the maths and engineering of large language models; use a tiny worked number or toy example",A:"building AI agents with LLMs and tools; use a concrete agent example"};
function runQuiz(host,module,qs,mode,opts={}){let i=0;const pq={};const t0=Date.now();let timer=null;
 if(opts.minutes){timer=setInterval(()=>{const left=opts.minutes*60-(Date.now()-t0)/1000;const el=document.getElementById("clock");if(el)el.textContent=left>0?`${Math.floor(left/60)}:${String(Math.floor(left%60)).padStart(2,"0")} left`:"time is up";if(left<=0){clearInterval(timer);qs.slice(i).forEach(q=>pq[q.id]=0);finish()}},1000)}
 function finish(){clearInterval(timer);const p=record(module,mode,qs.filter(q=>q.id in pq),pq);const n=module in BYID?BYID[module].questions.length:0;const partial=n&&Object.keys(pq).length/n<COURSE.minCoverage;
  const verdict=mode==="review"?"Review answers update your spaced-repetition boxes, not module bests.":partial?`Practice quiz (${Object.keys(pq).length}/${n} questions): it feeds review and weak topics. Mastery needs ≥ ${Math.round(COURSE.minCoverage*100)}% of the bank.`:p>=COURSE.mastery?"Mastery bar reached.":`Below the ${COURSE.mastery}% mastery bar. Review the misses and try again.`;
  const missed=qs.filter(q=>q.id in pq&&pq[q.id]<0.999);
  host.innerHTML=`<div class="qcard"><div class="result"><div class="big" style="color:${p>=COURSE.mastery?"var(--good)":"var(--coral)"}">${Math.round(p)}%</div><div><h3 style="font-size:28px">${mode==="exam"?"Exam":mode==="review"?"Review":"Quiz"} complete</h3><p>${verdict}</p></div></div>
  ${missed.length?`<h3 style="margin-top:18px;font-size:22px">Revisit</h3>${missed.map(q=>`<details class="fb bad"><summary>${esc(q.prompt.slice(0,110))}${q.prompt.length>110?"…":""}</summary><p><b>Answer:</b> ${esc(correctText(q))}</p><p>${esc(q.explanation)}</p></details>`).join("")}`:""}
  <div class="row" style="margin-top:16px">${module in BYID?`<a class="btn pri" href="#m-${module}-quiz">Back to the module</a>`:""}<a class="btn" href="#progress">See progress</a><a class="btn" href="#home">Home</a></div></div>`;renderChrome()}
 function show(){if(i>=qs.length){finish();return}const q=qs[i];let resp=q.type==="multi"?[]:null;let done=false;
  host.innerHTML=`<div class="qcard"><div class="qprog"><i style="width:${100*i/qs.length}%"></i></div><div class="qmeta"><span class="tag">${i+1} / ${qs.length}</span><span class="tag">${q.id}</span><span class="tag">${{mcq:"one answer",multi:"select all that apply",numeric:"number",free:"explain"}[q.type]}</span><span class="tag">difficulty ${q.difficulty}</span>${opts.minutes?'<span class="tag" id="clock"></span>':""}</div><div class="qtext"></div><div id="ans"></div><div id="fbk"></div><div class="row" style="margin-top:16px"><button class="btn pri" id="sub">Check</button><button class="btn" id="skip">Skip</button></div></div>`;
  host.querySelector(".qtext").textContent=q.prompt;const ans=$("#ans");
  if(q.type==="mcq"||q.type==="multi"){const box=mk('<div class="opts"></div>');q.options.forEach((o,j)=>{const L0=LETTERS[j];const b=mk(`<button class="opt" type="button"><span class="k">${L0}</span><span></span></button>`);b.lastChild.textContent=o;b.onclick=()=>{if(done)return;if(q.type==="mcq"){resp=L0;box.querySelectorAll(".opt").forEach(x=>x.classList.remove("sel"));b.classList.add("sel")}else{resp=resp.includes(L0)?resp.filter(x=>x!==L0):[...resp,L0];b.classList.toggle("sel")}};box.append(b)});ans.append(box)}
  else if(q.type==="numeric"){const inp=mk('<input type="text" inputmode="decimal" id="numAns" placeholder="e.g. 0.25, 25% or 1/4" style="max-width:280px">');ans.append(inp);inp.onkeydown=e=>{if(e.key==="Enter")$("#sub").click()};setTimeout(()=>inp.focus(),0)}
  else{ans.append(mk('<textarea id="freeAns" placeholder="Write your explanation…" style="font-family:Inter;font-size:16px;min-height:120px"></textarea>'))}
  $("#skip").onclick=()=>{pq[q.id]=0;i++;show()};
  const ctx=TUTOR[QBYID[q.id]?.track]||TUTOR.L;
  $("#sub").onclick=()=>{if(done){i++;show();return}
   if(q.type==="free"){const text=$("#freeAns").value;done=true;$("#sub").hidden=true;$("#skip").hidden=true;
    const fb=$("#fbk");fb.innerHTML=`<div class="fb"><h4>Model answer</h4><p></p><ul>${(q.rubric||[]).map(r=>`<li>${esc(r)}</li>`).join("")}</ul><p class="small muted">${esc(q.explanation)}</p><p><b>Grade yourself</b>, or let Claude grade it against the rubric.</p><div class="row"><button class="btn" data-g="0">0 · missed it</button><button class="btn" data-g="1">1 · partly</button><button class="btn" data-g="2">2 · fully</button><button class="btn" id="aiGrade" hidden>Grade with Claude</button></div><div id="aiOut"></div></div>`;fb.querySelector("p").textContent=q.answer;
    fb.querySelectorAll("[data-g]").forEach(b=>b.onclick=()=>{pq[q.id]=grade(q,+b.dataset.g);i++;show()});
    if(SAMPLE&&text.trim()){const ab=$("#aiGrade");ab.hidden=false;ab.onclick=async()=>{ab.disabled=true;ab.textContent="Grading…";const out=$("#aiOut");try{const r=await SAMPLE.json(`You grade a student's short answer in a course on ${ctx.split(";")[0]}. Question: ${q.prompt}\nModel answer: ${q.answer}\nRubric points: ${(q.rubric||[]).join(" | ")}\nStudent answer: ${text}\nReturn JSON {"score": 0|1|2, "feedback": "two or three sentences, specific to the rubric"} where 2 = all key rubric points, 1 = some, 0 = none.`,{modelTier:"quick"});const sc=[0,1,2].includes(r?.score)?r.score:null;out.innerHTML=`<div class="ai"></div>`;out.firstChild.textContent=(sc!=null?`Claude's grade: ${sc}/2. `:"")+(r?.feedback||"");if(sc!=null){const use=mk(`<button class="btn pri" style="margin-top:8px">Accept ${sc}/2 and continue</button>`);use.onclick=()=>{pq[q.id]=grade(q,sc);i++;show()};out.append(use)}}catch(e){out.innerHTML='<p class="small muted">Claude couldn\'t grade this one. Grade yourself above.</p>'}ab.hidden=true}}
    return}
   if(q.type==="numeric")resp=$("#numAns").value;if(resp==null||(Array.isArray(resp)&&!resp.length)||resp===""){$("#fbk").innerHTML='<p class="small muted">Choose or type an answer first, or skip.</p>';return}
   const c=grade(q,resp);pq[q.id]=c;done=true;$("#skip").hidden=true;$("#sub").textContent=i===qs.length-1?"Finish":"Next question";
   if(q.options)host.querySelectorAll(".opt").forEach((b,j)=>{const L0=LETTERS[j];const right=q.type==="mcq"?q.answer===L0:q.answer.includes(L0);if(right)b.classList.add("right");else if(b.classList.contains("sel"))b.classList.add("wrong")});
   const cls=c>=0.999?"good":c>0?"part":"bad";$("#fbk").innerHTML=`<div class="fb ${cls}"><h4>${c>=0.999?"Correct":c>0?"Partly right":"Not quite"}</h4><p><b>Answer:</b> <span id="fa"></span></p><p id="fx"></p><button class="btn" id="aiEx" hidden>Explain it another way</button><div id="aiOut"></div></div>`;$("#fa").textContent=correctText(q);$("#fx").textContent=q.explanation;
   if(SAMPLE){const ab=$("#aiEx");ab.hidden=false;ab.onclick=async()=>{ab.disabled=true;ab.textContent="Thinking…";const out=$("#aiOut");out.innerHTML='<div class="ai"></div>';const box=out.firstChild;try{await SAMPLE(`You are a patient tutor for a beginner learning ${ctx}. Explain the idea behind this quiz question differently from the given explanation, in under 140 words, plain text, no markdown headings.\nQuestion: ${q.prompt}\nCorrect answer: ${correctText(q)}\nGiven explanation: ${q.explanation}\nStudent answered: ${Array.isArray(resp)?resp.join(""):resp}`,{modelTier:"quick",onText:({text})=>{box.textContent=text}})}catch(e){box.textContent="Claude isn't available for this right now."}ab.hidden=true}}};
 }show()}

/* ---- review & exam */
function trackPicker(id,cur){return `<label class="small" style="display:inline-grid;gap:3px;max-width:320px">Track<select id="${id}"><option value="all">All tracks</option>${COURSE.tracks.map(t=>`<option value="${t.code}" ${t.code===cur?"selected":""}>${esc(t.name)}</option>`).join("")}</select></label>`}
function viewReview(main){const studied=new Set(Object.keys(S.hist).map(k=>QBYID[k]?.module).filter(Boolean));
 const due=Object.values(S.hist).filter(h=>h.box<=2).length;
 main.innerHTML=`<section class="band"><h1>Review</h1><p>Spaced repetition over the modules you've studied. A fully correct answer moves a question up a box (1 → 5); anything else sends it back to box 1. Lowest boxes and longest-unseen come first.</p><div class="stats"><div class="stat"><b>${due}</b><span>in boxes 1–2</span></div><div class="stat"><b>${studied.size}</b><span>modules studied</span></div></div></section><div class="row" style="margin-bottom:14px">${trackPicker("rvT",pref("reviewTrack")||"all")}</div><div id="rv"></div>`;
 const draw=()=>{const t=$("#rvT").value;pref("reviewTrack",t);const pool=modsOf(t).filter(m=>studied.has(m.id)).flatMap(m=>m.questions);
  const key=q=>{const h=S.hist[q.id];return h?[h.box,h.last]:[1,0]};const ord=pool.map(q=>[key(q),Math.random(),q]).sort((a,b)=>a[0][0]-b[0][0]||a[0][1]-b[0][1]||a[1]-b[1]).map(x=>x[2]);
  const rv=$("#rv");rv.innerHTML="";if(!pool.length){rv.innerHTML='<div class="empty">Take a module quiz first; review draws on what you\'ve studied.</div>';return}
  const box=mk(`<div class="row"><button class="btn pri">Review 10 questions</button><button class="btn">Review 20</button><span class="muted small">${pool.length} questions in your pool</span></div>`);rv.append(box);box.children[0].onclick=()=>runQuiz(rv,"review",ord.slice(0,10),"review");box.children[1].onclick=()=>runQuiz(rv,"review",ord.slice(0,20),"review")};
 $("#rvT").onchange=draw;draw()}
function viewExam(main){const exams=S.attempts.filter(a=>a.mode==="exam");const best=exams.length?Math.max(...exams.map(a=>100*a.score/a.max)):null;
 main.innerHTML=`<section class="band"><h1>Exam</h1><p>Questions drawn at random from every module of a track (or all of them), against the clock. When time runs out, unanswered questions score 0. Pass mark ${COURSE.mastery}%.</p><div class="stats"><div class="stat"><b>${exams.length}</b><span>attempts</span></div><div class="stat"><b>${pct(best)}</b><span>best score</span></div></div></section><div class="row" style="margin-bottom:14px">${trackPicker("exT",pref("track")||"all")}</div><div id="ex"></div>`;
 const ex=$("#ex");const draw=()=>{const t=$("#exT").value;const n=modsOf(t).length;ex.innerHTML="";const per=[[2,3],[3,4.5],[1,1.5]];
  const box=mk(`<div class="row">${per.map(([k,mpq],i)=>`<button class="btn ${i?"":"pri"}">${k} per module · ${k*n} questions · ${Math.round(k*n*mpq/2)} min</button>`).join("")}</div>`);ex.append(box);
  per.forEach(([k,mpq],i)=>box.children[i].onclick=()=>{const qs=shuffle(modsOf(t).flatMap(m=>shuffle(m.questions).slice(0,k)));runQuiz(ex,"exam",qs,"exam",{minutes:Math.round(k*n*mpq/2)})})};
 $("#exT").onchange=draw;draw()}

/* ---- progress */
function toCSV(){return "timestamp,module,mode,score,max,per_question_json\n"+S.attempts.map(a=>{const mode=a.mode==="quiz"?"web":a.mode;return [new Date(a.t).toISOString().replace(/\.\d+Z$/,"Z"),a.module,mode,a.score.toFixed(3),a.max.toFixed(3),'"'+JSON.stringify(a.pq).replace(/"/g,'""')+'"'].join(",")}).join("\n")+"\n"+Object.entries(S.practicals).map(([m,p])=>`${new Date(S.updated||Date.now()).toISOString().replace(/\.\d+Z$/,"Z")},${m},practical,${p?"1.000":"0.000"},1.000,{}`).join("\n")}
function viewProgress(main){main.innerHTML=`<section class="band"><h1>Progress</h1><p>Every module's best and latest quiz, practical status and mastery, plus your full history. ${DBREF?"Saved to your account, so it follows you across devices.":"Saved in this browser."}</p><div class="stats"><div class="stat"><b>${courseScore("all").toFixed(1)}</b><span>overall score (quizzes 70%, practicals 30%)</span></div>${COURSE.tracks.map(t=>`<div class="stat"><b>${courseScore(t.code).toFixed(1)}</b><span>${esc(t.name)}</span></div>`).join("")}<div class="stat"><b>${S.attempts.length}</b><span>quiz attempts</span></div></div></section>
 ${COURSE.tracks.map(t=>`<div class="panel" style="margin-bottom:18px"><h3>${esc(t.name)}</h3><div class="tw"><table class="tbl"><tr><th>module</th><th class="n">tries</th><th class="n">latest</th><th class="n">best</th><th>practical</th><th>read</th><th>mastered</th></tr>${modsOf(t.code).map(m=>{const s=status(m.id);return `<tr><td><a href="#m-${m.id}">${m.id} ${esc(m.title)}</a></td><td class="n">${s.tries}</td><td class="n">${pct(s.latest)}</td><td class="n">${pct(s.best)}</td><td>${s.prac==="n/a"?"n/a":s.prac===true?"pass":s.prac===false?"fail":"–"}</td><td>${s.read?"✓":""}</td><td>${s.mastered?'<span class="tag ok">yes</span>':""}</td></tr>`}).join("")}</table></div></div>`).join("")}
 <div class="grid2" style="margin-top:22px"><div class="panel"><h3>Recent attempts</h3>${S.attempts.length?S.attempts.slice(-12).reverse().map(a=>`<div class="histrow"><span>${new Date(a.t).toLocaleDateString()}</span><span>${a.module}</span><span class="muted">${a.mode} · ${Object.keys(a.pq).length} q</span><b class="kv">${pct(a.max?100*a.score/a.max:0)}</b></div>`).join(""):'<p class="muted">Nothing yet.</p>'}</div>
 <div class="panel"><h3>Move your progress</h3><p class="small">Copy this into <code>docs/learn/progress/scores.csv</code> to merge with the command-line tracker, or save the JSON to restore it here later.</p><textarea id="exp" readonly style="min-height:110px"></textarea><div class="row" style="margin-top:8px"><button class="btn" id="eCsv">Show CSV</button><button class="btn" id="eJson">Show JSON</button><button class="btn" id="eCopy">Copy</button></div>
 <p class="small" style="margin-top:14px">Restore from JSON:</p><textarea id="imp" placeholder='Paste progress JSON here' style="min-height:70px"></textarea><div class="row" style="margin-top:8px"><button class="btn" id="iGo">Restore</button><span class="confirm" id="rst"><button class="btn" id="rGo">Reset all progress</button></span></div><p class="small" id="msg"></p></div></div>`;
 const ex=$("#exp");ex.value=toCSV();$("#eCsv").onclick=()=>ex.value=toCSV();$("#eJson").onclick=()=>ex.value=JSON.stringify(S);$("#eCopy").onclick=e=>{navigator.clipboard?.writeText(ex.value).then(()=>e.target.textContent="Copied",()=>{ex.select();e.target.textContent="Selected: press Ctrl+C"})};
 $("#iGo").onclick=()=>{try{const s=JSON.parse($("#imp").value);if(s.v!==1||!Array.isArray(s.attempts))throw 0;S=s;save();route()}catch(e){$("#msg").textContent="That doesn't look like exported progress JSON."}};
 $("#rGo").onclick=()=>{const c=$("#rst");c.innerHTML='<span class="small">Erase every score?</span><button class="btn" id="rYes" style="border-color:var(--coral);color:var(--coral)">Yes, reset</button><button class="btn" id="rNo">Cancel</button>';$("#rYes").onclick=()=>{S=FRESH();save();route()};$("#rNo").onclick=()=>route()}}

/* ================================================================ router & boot */
function route(){if(!COURSE)return;const h=location.hash.slice(1)||"home";document.body.classList.remove("railopen");const main=$("#main");main.innerHTML="";
 document.querySelectorAll("#nav a").forEach(a=>a.classList.toggle("on",a.dataset.v===h));
 const m=h.match(/^m-([A-Z]?\d\d)(?:-(lab|quiz|practical))?$/);
 if(m){if(BYID[m[1]])pref("track",BYID[m[1]].track);viewModule(main,m[1],m[2]||"lesson")}else if(h==="review")viewReview(main);else if(h==="exam")viewExam(main);else if(h==="progress")viewProgress(main);else viewHome(main);
 renderChrome();window.scrollTo(0,0)}
window.addEventListener("hashchange",route);
$("#menuBtn").onclick=()=>document.body.classList.toggle("railopen");
document.addEventListener("click",e=>{if(document.body.classList.contains("railopen")&&!e.target.closest(".rail")&&!e.target.closest("#menuBtn"))document.body.classList.remove("railopen")});
async function boot(){try{const res=await fetch("course.json");if(!res.ok)throw new Error(res.status);const reader=res.body.getReader();const chunks=[];let got=0;for(;;){const {done,value}=await reader.read();if(done)break;chunks.push(value);got+=value.length;$("#bootBytes").textContent=Math.round(got/1024)+" KB"}
  const txt=new TextDecoder().decode(await new Blob(chunks).arrayBuffer());COURSE=JSON.parse(txt)}catch(e){$("#main").innerHTML='<div class="empty">The course data could not be loaded. Reload the page to try again.</div>';return}
 COURSE.tracks.forEach(t=>{TRACKS[t.code]=t;t.parts.forEach(p=>p.modules.forEach(id=>{}))});
 COURSE.modules.forEach(m=>{BYID[m.id]=m;m.questions.forEach(q=>{q.module=m.id;q.track=m.track;QBYID[q.id]=q})});
 const local=loadLocal();if(local)S=local;route();connect();
 if(window.claude?.use)claude.use("sample").then(s=>{SAMPLE=s||null}).catch(()=>{})}
boot();
