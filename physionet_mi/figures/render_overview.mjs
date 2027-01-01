// Reproduce the two overview SVG figures using the archived experiment tables.
// Run: node physionet_mi/figures/render_overview.mjs (Node.js 18+; no dependencies).
import {readFileSync,writeFileSync} from 'node:fs';
function render(metricsCSV,lineageCSV) {
  function csv(s){const a=[];let r=[],v="",q=false;for(let i=0;i<s.length;i++){let c=s[i];if(q){if(c==='"'&&s[i+1]==='"'){v+='"';i++;}else if(c==='"')q=false;else v+=c;}else if(c==='"')q=true;else if(c===','){r.push(v);v="";}else if(c==='\n'){r.push(v);a.push(r);r=[];v="";}else if(c!=="\r")v+=c;}if(v||r.length){r.push(v);a.push(r);}const h=a.shift();return a.filter(x=>x.length===h.length).map(x=>Object.fromEntries(h.map((k,i)=>[k,x[i]])));}
  const lin=csv(lineageCSV), map=new Map(csv(metricsCSV).map(x=>[x.candidate_id,x]));
  const rows=lin.filter(x=>x.is_carryover==="0").map(x=>({round:x.round,id:x.program_id,val:+map.get(x.candidate_id).validation_balanced_accuracy*100,test:+map.get(x.candidate_id).test_balanced_accuracy*100}));
  if(rows.length!==50||rows.some(r=>!Number.isFinite(r.val)||!Number.isFinite(r.test)))throw Error("Expected 50 complete, unique programs");
  const fmt=n=>n.toFixed(2), esc=s=>String(s).replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;");
  const txt=(x,y,s,size=18,weight=400,anchor="start",fill="#242B32",extra="")=>`<text x="${x}" y="${y}" font-family="DejaVu Sans, Arial, sans-serif" font-size="${size}" font-weight="${weight}" text-anchor="${anchor}" fill="${fill}" ${extra}>${esc(s)}</text>`;
  const line=(x1,y1,x2,y2,c,w=1,d="")=>`<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="${c}" stroke-width="${w}"${d?` stroke-dasharray="${d}"`:""}/>`;
  const rect=(x,y,w,h,c)=>`<rect x="${x}" y="${y}" width="${w}" height="${h}" fill="${c}"/>`;
  const svg=(w,h,title,b)=>`<svg xmlns="http://www.w3.org/2000/svg" width="${w}" height="${h}" viewBox="0 0 ${w} ${h}" role="img"><title>${esc(title)}</title>${rect(0,0,w,h,"#ffffff")}${b.join("\n")}</svg>\n`;
  const bestVal=rows.reduce((a,b)=>a.val>b.val?a:b), bestTest=rows.reduce((a,b)=>a.test>b.test?a:b);
  const barData=[["HL Best Test",bestTest.test,"#245B85",true],["REVE-Base (Fine-tuned)",64.8,"#888F97",false],["MIND-EEG-Large (Fine-tuned)",61.4,"#B5BBC2",false],["HL Best Validation",bestVal.val,"#528CB2",true]];
  let b=[];
  const W=1460,H=560,L=500,R=1418,T=106,B=462, bx=v=>L+(R-L)*v/76;
  b.push(txt(32,54,"PhysioNet-MI · Four-class decoding",34,700,"start","#202B35"));
  for(let v=0;v<=70;v+=10){let xx=bx(v);b.push(line(xx,T,xx,B,"#E8EBEE",1.3),txt(xx,B+31,v,21,400,"middle","#60676F"));}
  barData.forEach(([name,v,c,hl],i)=>{
    let yy=154+i*86;b.push(txt(L-23,yy+9,name,25,hl?700:400,"end"),rect(L,yy-25,bx(v)-L,50,c),txt(bx(v)+11,yy+9,fmt(v)+"%",26,700));
  });
  b.push(line(L,B,R,B,"#D1D5DA",1.3),txt((L+R)/2,535,"Balanced accuracy (%)",22,400,"middle","#505860"));
  const bar=svg(W,H,"PhysioNet-MI balanced accuracy comparison",b);
  b=[];
  const w=1600,h=620, l=105,r=1575,t=142,bot=488;
  const Y=v=>bot-(v-30)*(bot-t)/40;
  let pos=1;const xs=[], groups=[];
  for(let k=1;k<=9;k++){const name="R"+k, rr=rows.filter(x=>x.round===name);let start=pos;
    rr.forEach((row,i)=>{if(k===3&&i===9)pos+=.8;xs.push({...row,pos});pos+=1;});
    groups.push({name,start,end:pos-1,n:rr.length});pos+=2;
  }
  const X=p=>l+(p-.3)*(r-l)/(xs[xs.length-1].pos+.4);
  b.push(txt(w/2,36,"EEG-HL performance across R1–R9",28,700,"middle","#172431"));
  const legends=[[410,73,"#1F77B4","", "Validation BA"],[410,103,"#FF7F0E","10 6","Test BA · retrospective"],[810,73,"#1F77B4","2 5","REVE-Base fine-tuned · 64.8%"],[810,103,"#1F77B4","12 5 2 5","MIND-EEG Large fine-tuned · 61.4%"]];
  for(const [xx,yy,c,d,s] of legends)b.push(line(xx,yy,xx+45,yy,c,3,d),txt(xx+55,yy+6,s,17));
  for(let v=30;v<=70;v+=10)b.push(line(l,Y(v),r,Y(v),"#E8EBEE",1),txt(l-13,Y(v)+6,v,19,400,"end"));
  for(let i=0;i<groups.length-1;i++){let x=X((groups[i].end+groups[i+1].start)/2);b.push(line(x,t,x,bot,"#B7CBD7",1));}
  const branch=X((xs[26].pos+xs[27].pos)/2);b.push(line(branch,t,branch,bot,"#C4D6DF",1,"2 4"));
  for(const [v,d] of [[64.8,"2 5"],[61.4,"12 5 2 5"]])b.push(line(l,Y(v),r,Y(v),"#1F77B4",2.1,d));
  for(const [key,c,d] of [["val","#1F77B4",""],["test","#FF7F0E","10 6"]]){
    const points=xs.map(z=>`${X(z.pos).toFixed(2)},${Y(z[key]).toFixed(2)}`).join(" ");
    b.push(`<polyline points="${points}" fill="none" stroke="${c}" stroke-width="3.2" stroke-linejoin="round" stroke-linecap="butt"${d?` stroke-dasharray="${d}"`:""}/>`);
  }
  b.push(line(l,t,l,bot,"#202020",1.4),line(l,bot,r,bot,"#202020",1.4),txt(32,(t+bot)/2,"Balanced accuracy (%)",20,400,"middle","#242B32",`transform="rotate(-90 32 ${(t+bot)/2})"`));
  groups.forEach(g=>{let xx=X((g.start+g.end)/2);b.push(line(xx,bot,xx,bot+5,"#202020",1),txt(xx,bot+24,g.name,17,500,"middle"),txt(xx,bot+43,`(n=${g.n})`,15,400,"middle"));});
  b.push(txt((l+r)/2,bot+75,"Development round",20,400,"middle"),txt(w/2,590,"Candidate-menu order; lines do not represent parent–child ancestry. R3 includes 9 integrated and 6 motor-focused programs.",13,400,"middle"),txt(w/2,608,"Published model scores are references; HL test results are retrospective.",13,400,"middle"));
  const evolution=svg(w,h,"EEG-HL performance across R1–R9",b);
  return {bar,evolution,bestVal,bestTest,counts:groups.map(g=>g.n)};
}
const read=name=>readFileSync(new URL('../../results/visualization/'+name,import.meta.url),'utf8');
const output=render(read('candidate_metrics.csv'),read('candidate_lineage.csv'));
writeFileSync(new URL('ba_comparison.svg',import.meta.url),output.bar);
writeFileSync(new URL('r1_r9_performance.svg',import.meta.url),output.evolution);
