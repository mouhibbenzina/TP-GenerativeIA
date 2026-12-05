(function(){'use strict';
var T=window.TD,PASS=50,t0=Date.now();
function find(w){for(var n=0;n<12;n++){try{if(w.API)return w.API;}catch(e){}if(!w.parent||w.parent===w)break;w=w.parent;}return null;}
var api=find(window);if(!api&&window.opener){try{api=find(window.opener);}catch(e){}}
var S={ok:false,
 init:function(){if(!api)return;try{this.ok=String(api.LMSInitialize(''))==='true';if(this.ok){var s=api.LMSGetValue('cmi.core.lesson_status');if(!s||s==='not attempted'){api.LMSSetValue('cmi.core.lesson_status','incomplete');api.LMSCommit('');}}}catch(e){this.ok=false;}},
 report:function(p,fin){if(!this.ok)return;try{api.LMSSetValue('cmi.core.score.min','0');api.LMSSetValue('cmi.core.score.max','100');api.LMSSetValue('cmi.core.score.raw',String(p));api.LMSSetValue('cmi.core.lesson_status',fin?(p>=PASS?'passed':'failed'):'incomplete');api.LMSCommit('');}catch(e){}},
 end:function(){if(!this.ok)return;try{var s=Math.round((Date.now()-t0)/1000),p=function(n){return(n<10?'0':'')+n;};api.LMSSetValue('cmi.core.session_time','00'+p(Math.floor(s/3600))+':'+p(Math.floor(s%3600/60))+':'+p(s%60));api.LMSCommit('');api.LMSFinish('');}catch(e){}this.ok=false;}};
var app=document.getElementById('app'),i=0,res=[],cur,N=T.Q.length,TP=T.Q.reduce(function(s,q){return s+q.p;},0);
function el(t,c,x){var e=document.createElement(t);if(c)e.className=c;if(x!=null)e.textContent=x;return e;}
function shuffle(a){for(var k=a.length-1;k>0;k--){var j=Math.floor(Math.random()*(k+1)),t=a[k];a[k]=a[j];a[j]=t;}return a;}
function load(){var q=T.Q[i];cur={q:q,sel:q.k==='multi'?[]:null,done:false};
 if(q.k==='dnd'){cur.pl=q.zones.map(function(){return[];});cur.order=shuffle(q.items.map(function(_,k){return k;}));}
 view();window.scrollTo(0,0);}
function frac(){var q=cur.q,ok=0,ko=0,mx=0;
 if(q.k==='qcm')return cur.sel===q.c?1:0;
 if(q.k==='multi'){cur.sel.forEach(function(k){q.c.indexOf(k)>-1?ok++:ko++;});return Math.max(0,(ok-ko)/q.c.length);}
 q.zones.forEach(function(z,zi){mx+=z.c.length;cur.pl[zi].forEach(function(id){z.c.indexOf(id)>-1?ok++:ko++;});});return Math.max(0,(ok-ko)/mx);}
function ready(){var q=cur.q;return q.k==='qcm'?cur.sel!==null:q.k==='multi'?cur.sel.length>0:cur.pl.some(function(s){return s.length;});}
function pct(){var s=0;res.forEach(function(r){s+=r.f*r.p;});return Math.round(s/TP*100);}
function validate(){res[i]={f:frac(),p:cur.q.p};cur.done=true;cur.sel=cur.q.k==='dnd'?null:cur.sel;S.report(pct(),false);view();}
/* glisser-déposer */
function lift(id,from){if(from!=null&&from!=='')cur.pl[+from]=cur.pl[+from].filter(function(x){return x!==id;});}
function put(id,zi,from){var q=cur.q;lift(id,from);
 if(!q.items[id].r)cur.pl.forEach(function(s){var p=s.indexOf(id);if(p>-1)s.splice(p,1);});
 if(q.zones[zi].cap===1)cur.pl[zi]=[];if(cur.pl[zi].indexOf(id)<0)cur.pl[zi].push(id);cur.sel=null;view();}
function drag(e){var v=(e.dataTransfer.getData('text/plain')||'').split(':');return v[0]===''?null:{id:+v[0],from:v[1]};}
function chip(id,from){var q=cur.q,c=el('button','chip'+(from==null&&q.items[id].r?' reuse':'')),m='';c.type='button';
 if(cur.done&&from!=null){m=q.zones[from].c.indexOf(id)>-1?'✓ ':'✗ ';c.className+=m==='✓ '?' ok':' ko';}
 c.textContent=m+q.items[id].t;if(from==null&&cur.sel===id)c.className+=' sel';c.draggable=!cur.done;
 c.addEventListener('dragstart',function(e){e.dataTransfer.setData('text/plain',id+':'+(from==null?'':from));e.dataTransfer.effectAllowed='move';});
 c.addEventListener('click',function(e){e.stopPropagation();if(cur.done)return;if(from!=null){if(cur.sel!==null)put(cur.sel,from,null);else{lift(id,from);view();}}else{cur.sel=cur.sel===id?null:id;view();}});return c;}
function zone(zi,inl){var z=cur.q.zones[zi],b=el(inl?'span':'div','zone'+(inl?' inl':'')),s=el('span','slot');b.tabIndex=0;
 if(!inl&&z.l)b.appendChild(el('div','zl',z.l));
 cur.pl[zi].forEach(function(id){s.appendChild(chip(id,zi));});
 if(!cur.pl[zi].length)s.appendChild(el('span','ph',inl?'…':'Déposez ici'));b.appendChild(s);
 if(!cur.done){
  b.addEventListener('dragover',function(e){e.preventDefault();b.classList.add('over');});
  b.addEventListener('dragleave',function(){b.classList.remove('over');});
  b.addEventListener('drop',function(e){e.preventDefault();var d=drag(e);if(d)put(d.id,zi,d.from);});
  b.addEventListener('click',function(){if(cur.sel!==null)put(cur.sel,zi,null);});
  b.addEventListener('keydown',function(e){if((e.key==='Enter'||e.key===' ')&&cur.sel!==null){e.preventDefault();put(cur.sel,zi,null);}});}
 return b;}
function dndBody(q){var w=el('div','dnd'+(q.mono?' mono':''));
 if(q.code){var pre=el('pre','code');q.code.split(/\{(\d+)\}/).forEach(function(s,k){k%2?pre.appendChild(zone(+s,true)):pre.appendChild(document.createTextNode(s));});w.appendChild(pre);}
 else{var gs=[],gm={};q.zones.forEach(function(z,zi){var g=z.g||'';if(!gm[g]){gm[g]=[];gs.push(g);}gm[g].push(zi);});
  gs.forEach(function(g){if(g)w.appendChild(el('h3',null,g));var row=el('div','zones'+(q.col?' col':''));
   gm[g].forEach(function(zi,k){if(q.flow&&k)row.appendChild(el('span','arr','→'));row.appendChild(zone(zi));});w.appendChild(row);});}
 var bank=el('div','bank'),pool=el('div','pool');
 cur.order.forEach(function(id){if(q.items[id].r||!cur.pl.some(function(s){return s.indexOf(id)>-1;}))pool.appendChild(chip(id,null));});
 if(!pool.children.length)pool.appendChild(el('span','ph','Tous les éléments sont placés.'));bank.appendChild(pool);
 if(!cur.done){bank.addEventListener('dragover',function(e){e.preventDefault();bank.classList.add('over');});
  bank.addEventListener('dragleave',function(){bank.classList.remove('over');});
  bank.addEventListener('drop',function(e){e.preventDefault();var d=drag(e);if(d){lift(d.id,d.from);view();}});}
 w.appendChild(bank);return w;}
function qcmBody(q){var multi=q.k==='multi',box=el('div','opts');
 q.o.forEach(function(t,k){var b=el('button','opt'),on=multi?cur.sel.indexOf(k)>-1:cur.sel===k,good=multi?q.c.indexOf(k)>-1:q.c===k;b.type='button';
  b.appendChild(el('span','k',String.fromCharCode(65+k)));b.appendChild(document.createTextNode(t));
  if(on)b.className+=' on';if(cur.done)b.className='opt'+(good?' ok':on?' ko':'');
  b.addEventListener('click',function(){if(cur.done)return;if(multi){var p=cur.sel.indexOf(k);p>-1?cur.sel.splice(p,1):cur.sel.push(k);}else cur.sel=k;view();});box.appendChild(b);});return box;}
function head(){var h=el('header','hero');h.appendChild(el('span','badge','Module '+T.id));h.appendChild(el('h1',null,T.title));h.appendChild(el('p',null,T.sub));return h;}
function view(){app.innerHTML='';app.appendChild(head());var q=cur.q,pg=el('div','prog');
 T.Q.forEach(function(_,k){pg.appendChild(el('i',k<i||(k===i&&cur.done)?'d':k===i?'c':''));});app.appendChild(pg);
 var card=el('div','card'),m=el('div','meta');
 m.appendChild(el('span','chip2','Question '+(i+1)+' / '+N));
 m.appendChild(el('span',null,'Niveau '+'●'.repeat(q.lv)+'○'.repeat(3-q.lv)+' · '+q.p+(q.p>1?' points':' point')+(q.k==='multi'?' · plusieurs réponses possibles':'')));
 card.appendChild(m);card.appendChild(el('h2',null,q.q));
 if(q.k!=='dnd'&&q.code)card.appendChild(el('pre','code',q.code));
 card.appendChild(q.k==='dnd'?dndBody(q):qcmBody(q));
 if(cur.done){var f=res[i].f,v=el('div','fb '+(f===1?'ok':f>0?'mid':'ko'));
  v.appendChild(el('strong',null,f===1?'Bravo !':f>0?'Partiellement juste.':'Pas tout à fait.'));v.appendChild(el('p',null,q.e));card.appendChild(v);}
 var ft=el('div','foot'),b=el('button','btn',cur.done?(i<N-1?'Question suivante →':'Voir mon résultat'):'Valider');b.type='button';b.disabled=!cur.done&&!ready();
 b.addEventListener('click',function(){if(!cur.done)validate();else if(i<N-1){i++;load();}else final();});
 ft.appendChild(b);card.appendChild(ft);app.appendChild(card);}
function final(){var p=pct();S.report(p,true);app.innerHTML='';app.appendChild(head());
 var card=el('div','card res'),r=el('div','ring'),b=el('b',null,p+' %');r.style.setProperty('--v',p);r.appendChild(b);card.appendChild(r);
 card.appendChild(el('h2',null,p>=80?'Excellent travail !':p>=50?'Bien : les bases sont là.':'À consolider : relisez les diapos signalées.'));
 var ul=el('ul','rec');T.Q.forEach(function(q,k){var f=res[k].f,li=el('li');li.appendChild(el('span','s',f===1?'✓':f>0?'◐':'✗'));li.appendChild(el('span',null,(k+1)+'. '+q.q));ul.appendChild(li);});
 card.appendChild(ul);card.appendChild(el('p','small',S.ok?'✔ Note envoyée à Moodle.':'Mode hors Moodle : la note n’est pas enregistrée.'));
 var ft=el('div','foot'),n=el('button','btn','Recommencer');n.type='button';n.addEventListener('click',function(){i=0;res=[];load();});ft.appendChild(n);card.appendChild(ft);app.appendChild(card);}
S.init();load();
window.addEventListener('beforeunload',function(){S.end();});window.addEventListener('unload',function(){S.end();});
})();
