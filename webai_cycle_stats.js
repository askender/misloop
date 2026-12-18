#!/usr/bin/env node
// 345 个去重循环两两双座位对局的平局率与平均回合数（纯引擎，不涉及 AI）。
// 用法：node webai_cycle_stats.js > logs/webai_cycles_draw_stats.json
const fs=require('fs');
const path=require('path');
const HTML=fs.readFileSync(path.join(__dirname,'docs','意识迷途-可玩版.html'),'utf8'), L=HTML.split('\n');
const CORE=L.slice(372,853).join('\n'), V9=L.slice(873,924).join('\n');
const B64=(HTML.match(/<script id="v9-weights"[^>]*>([\s\S]*?)<\/script>/)||[])[1]||'';
const E=new Function('document', CORE+'\n'+V9+'\nreturn {makeState,applyRound};')({getElementById:id=>id==='v9-weights'?{textContent:B64}:null});
const Z={A:0,B:0};
const slim=l=>({round:l.round,actions:{A:l.actions.A,B:l.actions.B},hpBefore:Z,hpAfter:Z,dmg:Z,pops:[],over:l.over,winner:l.winner});
function cyc(s){return st=>s[(st.round-1)%s.length];}
function game(a,b){const st=E.makeState(true);const pa=cyc(a),pb=cyc(b);let g=0;while(!st.over&&g++<500){st.log.unshift(slim(E.applyRound(st,pa(st),pb(st))));}return st;}
const all=[];const C=['R','G','B'];
for(let len=1;len<=5;len++){const tot=3**len;for(let k=0;k<tot;k++){let x=k,s='';for(let i=0;i<len;i++){s+=C[x%3];x=(x/3)|0;}all.push(s);}}
const mp=s=>{for(let p=1;p<=s.length;p++){if(s.length%p)continue;let ok=true;for(let i=0;i<s.length;i++)if(s[i]!==s[i%p]){ok=false;break;}if(ok)return s.slice(0,p);}return s;};
const set=[...new Set(all.map(mp))].sort((a,b)=>a.length-b.length||a.localeCompare(b));
let draw=0,tot=0,rounds=0;
for(let i=0;i<set.length;i++)for(let j=i+1;j<set.length;j++){
  const st=game(set[i],set[j]); tot++; rounds+=st.round; if(st.winner==='draw') draw++;
  const st2=game(set[j],set[i]); tot++; rounds+=st2.round; if(st2.winner==='draw') draw++;
}
console.log(JSON.stringify({date:new Date().toISOString().slice(0,10),pairs:tot/2,games:tot,draws:draw,drawRate:+(draw/tot).toFixed(4),avgRounds:+(rounds/tot).toFixed(1)}));
