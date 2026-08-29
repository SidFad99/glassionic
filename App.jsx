import React, { useState, useMemo, useEffect } from "react";
import { LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, ScatterChart, Scatter,
  ReferenceLine, BarChart, Bar, ResponsiveContainer, Cell } from "recharts";
import ENG from "./engine.json";

/* GlassIonic — Li+/Na+ conductivity of oxide & oxyhalide glasses.
   LightGBM trained on curated SciGlass data (element-level; incl. F/Cl/Br/I). In-browser. */
const M=ENG.metrics, P=ENG.props, ELS=ENG.els, COLS=ENG.cols, ANALOGS=ENG.analogs;
const TH={bg:"#0D1418",panel:"#151E25",p2:"#1B262E",line:"#26343D",ink:"#E9EFF2",mut:"#8496A0",faint:"#5A6B75",am:"#F5B942",te:"#54D6C6",sl:"#6E8FB5",ro:"#C77C82"};

const COMPS={
 "Modifier oxides":[["Li₂O",{Li:2,O:1}],["Na₂O",{Na:2,O:1}],["K₂O",{K:2,O:1}],["Rb₂O",{Rb:2,O:1}],["Cs₂O",{Cs:2,O:1}],["MgO",{Mg:1,O:1}],["CaO",{Ca:1,O:1}],["SrO",{Sr:1,O:1}],["BaO",{Ba:1,O:1}],["ZnO",{Zn:1,O:1}],["PbO",{Pb:1,O:1}]],
 "Network formers & intermediates":[["SiO₂",{Si:1,O:2}],["B₂O₃",{B:2,O:3}],["P₂O₅",{P:2,O:5}],["Al₂O₃",{Al:2,O:3}],["GeO₂",{Ge:1,O:2}],["TeO₂",{Te:1,O:2}],["TiO₂",{Ti:1,O:2}],["ZrO₂",{Zr:1,O:2}],["Ga₂O₃",{Ga:2,O:3}],["As₂O₃",{As:2,O:3}],["Sb₂O₃",{Sb:2,O:3}],["Nb₂O₅",{Nb:2,O:5}],["Ta₂O₅",{Ta:2,O:5}],["SnO₂",{Sn:1,O:2}],["WO₃",{W:1,O:3}],["Bi₂O₃",{Bi:2,O:3}],["Si₃N₄",{Si:3,N:4}]],
 "Halide salts (F · Cl · Br · I)":[["LiF",{Li:1,F:1}],["NaF",{Na:1,F:1}],["KF",{K:1,F:1}],["CaF₂",{Ca:1,F:2}],["MgF₂",{Mg:1,F:2}],["BaF₂",{Ba:1,F:2}],["SrF₂",{Sr:1,F:2}],["ZnF₂",{Zn:1,F:2}],["AlF₃",{Al:1,F:3}],["PbF₂",{Pb:1,F:2}],["LiCl",{Li:1,Cl:1}],["NaCl",{Na:1,Cl:1}],["ZnCl₂",{Zn:1,Cl:2}],["PbCl₂",{Pb:1,Cl:2}],["LiBr",{Li:1,Br:1}],["NaBr",{Na:1,Br:1}],["LiI",{Li:1,I:1}],["NaI",{Na:1,I:1}],["KI",{K:1,I:1}],["RbI",{Rb:1,I:1}],["CsI",{Cs:1,I:1}]],
 "Chalcogenides (sulfide · selenide)":[["Li₂S",{Li:2,S:1}],["Na₂S",{Na:2,S:1}],["P₂S₅",{P:2,S:5}],["SiS₂",{Si:1,S:2}],["GeS₂",{Ge:1,S:2}],["B₂S₃",{B:2,S:3}],["Al₂S₃",{Al:2,S:3}],["As₂S₃",{As:2,S:3}],["Sb₂S₃",{Sb:2,S:3}],["ZnS",{Zn:1,S:1}],["Li₂Se",{Li:2,Se:1}],["Na₂Se",{Na:2,Se:1}],["GeSe₂",{Ge:1,Se:2}]],
};
const PRESETS=[
 ["30 Na₂O·70 SiO₂",[["Na₂O",{Na:2,O:1},30],["SiO₂",{Si:1,O:2},70]]],
 ["25 Li₂O·75 B₂O₃",[["Li₂O",{Li:2,O:1},25],["B₂O₃",{B:2,O:3},75]]],
 ["40 Na₂O·40 P₂O₅·20 NaF",[["Na₂O",{Na:2,O:1},40],["P₂O₅",{P:2,O:5},40],["NaF",{Na:1,F:1},20]]],
 ["50 Na₂O·30 B₂O₃·20 NaI",[["Na₂O",{Na:2,O:1},50],["B₂O₃",{B:2,O:3},30],["NaI",{Na:1,I:1},20]]],
 ["50 Li₂O·30 P₂O₅·20 LiF",[["Li₂O",{Li:2,O:1},50],["P₂O₅",{P:2,O:5},30],["LiF",{Li:1,F:1},20]]],
 ["70 Li₂S·30 P₂S₅",[["Li₂S",{Li:2,S:1},70],["P₂S₅",{P:2,S:5},30]]],
];
const T_OPTS=[[293,"20 °C"],[373,"100 °C"],[423,"150 °C"],[573,"300 °C"]];

function atomFrac(comps){ let t=0; const a={}; comps.forEach(c=>{if(c.frac>0){for(const k in c.atoms){a[k]=(a[k]||0)+c.frac*c.atoms[k]; t+=c.frac*c.atoms[k];}}}); if(!t)return{}; for(const e in a)a[e]/=t; return a; }
function buildFeats(at,ion,T){
  let mod=0,form=0,anion=0,half=0,cw=0,field=0,anEN=0,anR=0;
  for(const e in at){const v=at[e],p=P[e]; if(!p)continue;
    if(p.role==="m")mod+=v; else if(p.role==="f")form+=v; else anion+=v;
    if(p.role!=="a"){cw+=v; field+=v*p.z/(p.r*p.r);} else {anEN+=v*p.en; anR+=v*p.r;}
    if(e==="F"||e==="Cl"||e==="Br"||e==="I")half+=v;}
  const sulf=(at.S||0)+(at.Se||0);
  field=cw?field/cw:0; anEN=anion?anEN/anion:0; anR=anion?anR/anion:0;
  let ncomp=0; for(const e in at) if(at[e]>0.02)ncomp++;
  const d={mod,form,anion,halide:half,sulfide:sulf,field,anEN,anR,ncomp,carrier:at[ion]||0,T_K:T,invT:1000/T};
  for(const e of ELS) d["a_"+e]=at[e]||0;
  return COLS.map(c=>d[c]||0);
}
function evalM(ion,x){ let s=0; for(const tr of ENG.models[ion].trees){ let n=0; while(tr.f[n]>=0) n=x[tr.f[n]]<=tr.t[n]?tr.l[n]:tr.r[n]; s+=tr.v[n]; } return s; }
const sci=(l)=>{ if(l==null)return{m:"—",e:""}; const e=Math.floor(l); return {m:Math.pow(10,l-e).toFixed(1),e}; };

export default function App(){
  const [tab,setTab]=useState("predict");
  const [ion,setIon]=useState("Na");
  const [T,setT]=useState(293);
  const [search,setSearch]=useState("");
  const [comps,setComps]=useState(PRESETS[0][1].map(([label,atoms,frac])=>({id:crypto.randomUUID(),label,atoms,frac})));
  const at=useMemo(()=>atomFrac(comps),[comps]);
  const libFiltered=useMemo(()=>{const q=search.toLowerCase().replace(/\s/g,"");if(!q)return ENG.library;return ENG.library.filter(c=>c.f.toLowerCase().includes(q)||c.cat.includes(q)||Object.keys(c.atoms).some(e=>e.toLowerCase()===q));},[search]);
  const present=useMemo(()=>{const p=[]; if(at.Na>0)p.push("Na"); if(at.Li>0)p.push("Li"); return p;},[at]);
  useEffect(()=>{ if(present.length&&!present.includes(ion)) setIon(present[0]); },[at]); //eslint-disable-line
  const has=(ion==="Na"?at.Na:at.Li)>0;
  const log=useMemo(()=> has?evalM(ion,buildFeats(at,ion,T)):null,[at,ion,T,has]);
  const rmse=M[ion].rmse;
  const arr=useMemo(()=> has?T_OPTS.map(([Tk])=>({x:1000/Tk,y:evalM(ion,buildFeats(at,ion,Tk))})):[],[at,ion,has]);
  const feat=useMemo(()=>has?buildFeats(at,ion,T):null,[at,ion,T,has]);
  const fget=(nm)=>feat?feat[COLS.indexOf(nm)]:0;
  const Dc=useMemo(()=>has?diffCoef(log,at,ion,T):null,[log,at,ion,T,has]);
  const near=useMemo(()=>{ const u={}; for(const e in at) if(at[e]>0.02)u[e]=at[e]*100;
    return ANALOGS.filter(a=>a.ion===ion).map(a=>{let d=0;const ks=new Set([...Object.keys(u),...Object.keys(a.c)]);
      ks.forEach(k=>d+=Math.pow((u[k]||0)-(a.c[k]||0),2)); return{...a,d:Math.sqrt(d)};}).sort((x,y)=>x.d-y.d).slice(0,3); },[at,ion]);

  const add=(label,atoms)=>setComps(c=>[...c,{id:crypto.randomUUID(),label,atoms,frac:c.length?25:50}]);
  const setF=(id,v)=>setComps(c=>c.map(x=>x.id===id?{...x,frac:Math.max(0,Math.min(100,v))}:x));
  const rm=(id)=>setComps(c=>c.filter(x=>x.id!==id));
  const load=p=>setComps(p.map(([label,atoms,frac])=>({id:crypto.randomUUID(),label,atoms,frac})));
  const S=sci(log), tot=comps.reduce((s,x)=>s+(x.frac||0),0);

  return (
  <div style={{background:TH.bg,color:TH.ink,minHeight:"100%",fontFamily:"system-ui,-apple-system,Segoe UI,Roboto,sans-serif"}}>
    <div style={{maxWidth:1180,margin:"0 auto",padding:"24px 20px 60px"}}>
      <div style={{fontSize:12,letterSpacing:3,color:TH.am,fontWeight:700}}>OXIDE · HALIDE · SULFIDE GLASS ELECTROLYTES · Li⁺ / Na⁺</div>
      <h1 style={{fontSize:31,fontWeight:800,margin:"4px 0 2px",letterSpacing:-0.5}}>GlassIonic&nbsp;— Conductivity Predictor</h1>
      <div style={{fontSize:13,color:TH.mut,margin:"0 0 10px"}}>by <span style={{color:TH.ink,fontWeight:600}}>Siddiq Fadhil</span> · Universiti Kebangsaan Malaysia · 2026</div>
      <p style={{color:TH.mut,maxWidth:840,lineHeight:1.5,margin:0,fontSize:14.5}}>
        Predict ionic conductivity of a glass from composition — oxide, halide (F/Cl/Br/I) and sulfide chemistries. A gradient-boosted model
        trained on {M.Na.n_glass.toLocaleString()} Na⁺ and {M.Li.n_glass.toLocaleString()} Li⁺ glasses curated from SciGlass. Runs entirely in your browser.</p>

      <div style={{display:"flex",gap:8,marginTop:16,marginBottom:8}}>
        {[["predict","Predictor"],["proof","Model & validation"],["physics","Physics"]].map(([k,l])=>(
          <button key={k} onClick={()=>setTab(k)} style={btn(tab===k?TH.am:TH.p2,tab===k?"#241a06":TH.mut,700)}>{l}</button>))}
      </div>

      {tab==="predict" ? (
      <div style={{display:"grid",gridTemplateColumns:"minmax(300px,0.9fr) 1.5fr",gap:16,alignItems:"start"}} className="g">
        <Panel>
          <Sec n="01" t="Build the glass"/>
          <div style={{display:"flex",gap:6,flexWrap:"wrap",marginBottom:12}}>
            {PRESETS.map(p=><button key={p[0]} onClick={()=>load(p[1])} style={btn(TH.p2,TH.mut)}>{p[0]}</button>)}</div>
          <div style={{display:"flex",flexDirection:"column",gap:8,marginBottom:6}}>
            {comps.map(x=>(
              <div key={x.id} style={{display:"flex",alignItems:"center",gap:9,background:TH.p2,borderRadius:10,padding:"8px 10px"}}>
                <span style={{fontWeight:700,minWidth:46,fontSize:15}}>{x.label}</span>
                <input type="range" min={0} max={100} value={x.frac} onChange={e=>setF(x.id,+e.target.value)} style={{flex:1,accentColor:TH.am}}/>
                <input type="number" min={0} max={100} value={x.frac} onChange={e=>setF(x.id,+e.target.value)} style={{width:48,background:TH.bg,color:TH.ink,border:`1px solid ${TH.line}`,borderRadius:6,padding:"3px 5px",fontSize:13}}/>
                <button onClick={()=>rm(x.id)} style={{...btn("transparent",TH.faint),padding:"3px 7px",fontSize:15}}>×</button>
              </div>))}
          </div>
          <div style={{fontSize:11,color:TH.faint,margin:"2px 2px 14px"}}>mol% · normalised (sum {tot.toFixed(0)}%)</div>
          <input value={search} onChange={e=>setSearch(e.target.value)} placeholder="Search compounds — formula, element or type (e.g. SiO2, Zr, fluoride)…"
            style={{width:"100%",boxSizing:"border-box",background:TH.bg,color:TH.ink,border:`1px solid ${TH.line}`,borderRadius:8,padding:"8px 11px",fontSize:13,marginBottom:8}}/>
          <div style={{maxHeight:300,overflowY:"auto",border:`1px solid ${TH.line}`,borderRadius:10,background:TH.bg}}>
            {libFiltered.length===0 && <div style={{padding:14,color:TH.faint,fontSize:12}}>No compound matches “{search}”.</div>}
            {libFiltered.map((c,i)=>(
              <div key={c.f} onClick={()=>add(c.f,c.atoms)}
                onMouseEnter={e=>e.currentTarget.style.background=TH.p2} onMouseLeave={e=>e.currentTarget.style.background="transparent"}
                style={{display:"flex",alignItems:"center",gap:9,padding:"7px 11px",cursor:"pointer",borderTop:i?`1px solid ${TH.line}`:"none"}}>
                <span style={{color:TH.am,fontWeight:700,fontSize:14,width:12}}>+</span>
                <span style={{flex:1,fontSize:13.5,fontWeight:600}}>{sub(c.f)}</span>
                <span style={{fontSize:9,color:CATCOL[c.cat]||TH.mut,border:`1px solid ${(CATCOL[c.cat]||TH.mut)}55`,borderRadius:5,padding:"1px 6px",textTransform:"uppercase",letterSpacing:.3}}>{c.cat}</span>
              </div>))}
          </div>
          <div style={{fontSize:11,color:TH.faint,marginTop:6}}>{ENG.library.length} compounds from SciGlass · scroll & click to add</div>
        </Panel>

        <div style={{display:"flex",flexDirection:"column",gap:16}}>
          <Panel>
            <div style={{display:"flex",gap:14,flexWrap:"wrap",alignItems:"center",marginBottom:14}}>
              <Sec n="02" t="Predicted conductivity"/><div style={{flex:1}}/>
              <Seg label="Ion" opts={[["Na","Na⁺"],["Li","Li⁺"]]} val={ion} set={setIon}/>
              <Seg label="Temp" opts={T_OPTS} val={T} set={setT}/>
            </div>
            {!has? <div style={{color:TH.faint,fontSize:14,padding:"10px 0"}}>Add a {ion==="Na"?"Na":"Li"}-bearing component (oxide, halide or sulfide) to predict.</div> :
            <>
              <div style={{display:"flex",alignItems:"flex-end",gap:14,flexWrap:"wrap"}}>
                <div style={{fontFamily:"ui-monospace,monospace"}}>
                  <span style={{fontSize:46,fontWeight:800,color:TH.am,lineHeight:1}}>{S.m}</span>
                  <span style={{fontSize:23,color:TH.am,fontWeight:700}}>&times;10<sup style={{fontSize:13}}>{S.e}</sup></span>
                  <span style={{fontSize:15,color:TH.mut,marginLeft:7}}>S cm⁻¹</span>
                </div>
                <div style={{fontSize:12.5,color:TH.mut,paddingBottom:5}}>at {T_OPTS.find(o=>o[0]===T)[1]}</div>
              </div>
              <div style={{marginTop:10,fontSize:12.5,color:TH.mut}}>
                Uncertainty ±{rmse} decades (10<sup>{(log-rmse).toFixed(1)}</sup> – 10<sup>{(log+rmse).toFixed(1)}</sup> S cm⁻¹). This band is the model’s held-out cross-validated RMSE — the error measured on glasses withheld from training (mean abs. error {M[ion].mae} dec), so it is calibrated for new compositions.
              </div>
              <div style={{display:"flex",alignItems:"center",gap:14,marginTop:14,paddingTop:14,borderTop:`1px solid ${TH.line}`}}>
                <div style={{textAlign:"center",minWidth:52}}>
                  <div style={{fontSize:34,fontWeight:800,color:GRADECOL[condGrade(log)]||TH.ink,fontFamily:"ui-monospace,monospace",lineHeight:1}}>{condScore(log)}</div>
                  <div style={{fontSize:9.5,color:TH.faint,letterSpacing:.5,marginTop:2}}>/ 100</div>
                </div>
                <div style={{flex:1}}>
                  <div style={{fontSize:13,fontWeight:700,color:GRADECOL[condGrade(log)]||TH.ink}}>{condGrade(log)} conductor</div>
                  <div style={{height:7,background:TH.line,borderRadius:4,marginTop:5,overflow:"hidden"}}><div style={{width:condScore(log)+"%",height:"100%",background:GRADECOL[condGrade(log)]||TH.te}}/></div>
                  <div style={{fontSize:10.5,color:TH.faint,marginTop:4}}>Conductivity score — better than {condScore(log)}% of the {(M.Na.n_glass+M.Li.n_glass).toLocaleString()} curated glasses at room temperature.</div>
                </div>
              </div>
            </>}
          </Panel>

          {has && <Panel>
            <Sec n="03" t="Diffusion coefficient"/>
            <div style={{display:"flex",gap:20,flexWrap:"wrap",alignItems:"center"}}>
              <div style={{fontFamily:"ui-monospace,monospace"}}><span style={{fontSize:30,fontWeight:800,color:TH.te}}>{Dc==null?"—":Dc.toExponential(1)}</span><span style={{fontSize:13,color:TH.mut,marginLeft:6}}>cm² s⁻¹</span></div>
              <div style={{fontSize:11.5,color:TH.mut}}>charge diffusion coefficient D<sub>σ</sub> of {ion}⁺ at {T_OPTS.find(o=>o[0]===T)[1]}</div>
            </div>
            <div style={{fontSize:10.5,color:TH.faint,marginTop:9,lineHeight:1.5}}>Derived from the predicted σ via the Nernst–Einstein relation (D<sub>σ</sub> = σ k<sub>B</sub>T / n q²; carrier density n from ionic volumes, Haven ratio ≈ 1).</div>
          </Panel>}

          {arr.length>0 && <Panel>
            <Sec n="04" t="Conductivity vs temperature"/>
            <div style={{height:210}}>
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={arr} margin={{top:6,right:16,left:2,bottom:4}}>
                  <CartesianGrid stroke={TH.line} strokeDasharray="3 3"/>
                  <XAxis dataKey="x" type="number" domain={['dataMin','dataMax']} tick={{fill:TH.mut,fontSize:11}} stroke={TH.line} label={{value:"1000/T (K⁻¹)",position:"insideBottom",offset:-2,fill:TH.faint,fontSize:11}}/>
                  <YAxis tick={{fill:TH.mut,fontSize:11}} stroke={TH.line} width={42} label={{value:"log₁₀ σ",angle:-90,position:"insideLeft",fill:TH.faint,fontSize:11}}/>
                  <Tooltip contentStyle={{background:TH.p2,border:`1px solid ${TH.line}`,borderRadius:8,color:TH.ink,fontSize:12}} labelFormatter={x=>`${Math.round(1000/x)} K`} formatter={v=>[Number(v).toFixed(1),"log₁₀σ"]}/>
                  <Line dataKey="y" stroke={TH.am} strokeWidth={2.6} dot={{r:3}}/>
                </LineChart>
              </ResponsiveContainer>
            </div>
          </Panel>}

          {near.length>0 && <Panel>
            <Sec n="05" t="Nearest real glasses in SciGlass"/>
            <div style={{display:"flex",flexDirection:"column",gap:8}}>
              {near.map((a,i)=>(
                <div key={i} style={{display:"flex",alignItems:"center",gap:8,background:TH.p2,borderRadius:9,padding:"8px 11px"}}>
                  <span style={{fontSize:12.5,flex:1}}>{Object.entries(a.c).sort((p,q)=>q[1]-p[1]).map(([k,v])=>`${k} ${v}`).join(" · ")}</span>
                  {a.hal&&<span style={{fontSize:9.5,color:TH.te,border:`1px solid ${TH.te}66`,borderRadius:5,padding:"1px 5px"}}>halide</span>}
                  {a.sul&&<span style={{fontSize:9.5,color:TH.sl,border:`1px solid ${TH.sl}66`,borderRadius:5,padding:"1px 5px"}}>sulfide</span>}
                  <span style={{fontFamily:"ui-monospace,monospace",fontWeight:700,color:TH.am}}>{Math.pow(10,a.s).toExponential(1)}</span>
                </div>))}
            </div>
            <div style={{fontSize:11,color:TH.faint,marginTop:8}}>Atomic % · measured room-temperature σ (S cm⁻¹).</div>
          </Panel>}
        </div>
      </div>
      ) : tab==="proof" ? (
      <div style={{display:"flex",flexDirection:"column",gap:16,marginTop:8}}>
        <Panel><Sec n="A" t="How the model works"/><Pipeline/></Panel>
        <Panel>
          <Sec n="B" t="Measured vs predicted conductivity (held-out)"/>
          <div style={{display:"grid",gridTemplateColumns:"1fr 1fr",gap:14}} className="g2">
            {["Na","Li"].map(io=>(
              <div key={io}>
                <div style={{fontSize:13,fontWeight:700,color:io==="Na"?TH.am:TH.te,marginBottom:4}}>{io}⁺ — cross-validated R² = {M[io].r2_group}</div>
                <div style={{height:300}}>
                  <ResponsiveContainer width="100%" height="100%">
                    <ScatterChart margin={{top:8,right:14,left:4,bottom:14}}>
                      <CartesianGrid stroke={TH.line} strokeDasharray="3 3"/>
                      <XAxis type="number" dataKey="x" domain={[-16,1]} tick={{fill:TH.mut,fontSize:10}} stroke={TH.line} label={{value:"measured log₁₀σ",position:"insideBottom",offset:-4,fill:TH.faint,fontSize:10}}/>
                      <YAxis type="number" dataKey="y" domain={[-16,1]} tick={{fill:TH.mut,fontSize:10}} stroke={TH.line} width={40} label={{value:"predicted",angle:-90,position:"insideLeft",fill:TH.faint,fontSize:10}}/>
                      <ReferenceLine segment={[{x:-16,y:-16},{x:1,y:1}]} stroke={TH.mut} strokeDasharray="5 4"/>
                      <Scatter data={ENG.parity[io].map(([x,y])=>({x,y}))} fill={io==="Na"?TH.am:TH.te} fillOpacity={0.5}/>
                    </ScatterChart>
                  </ResponsiveContainer>
                </div>
              </div>))}
          </div>
          <div style={{fontSize:11.5,color:TH.faint,marginTop:6}}>Each point is a glass the model never saw during training (held-out cross-validation). RMSE ≈ {M.Na.rmse} (Na⁺) and {M.Li.rmse} (Li⁺) decades across 17 orders of magnitude.</div>
        </Panel>
        <Panel>
          <Sec n="C" t="How the models compare"/>
          <div style={{height:282}}>
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={ENG.compare_data} margin={{top:8,right:8,left:0,bottom:34}}>
                <CartesianGrid stroke={TH.line} strokeDasharray="3 3"/>
                <XAxis dataKey="m" tick={{fill:TH.mut,fontSize:10}} stroke={TH.line} angle={-16} textAnchor="end" interval={0} height={52}/>
                <YAxis domain={[0.78,0.88]} tick={{fill:TH.mut,fontSize:10}} stroke={TH.line} width={36}/>
                <Tooltip contentStyle={{background:TH.p2,border:`1px solid ${TH.line}`,borderRadius:8,color:TH.ink,fontSize:12}}/>
                <Bar dataKey="Na" name="Na⁺" fill={TH.am}/><Bar dataKey="Li" name="Li⁺" fill={TH.te}/>
              </BarChart>
            </ResponsiveContainer>
          </div>
          <div style={{fontSize:12.5,color:TH.mut,lineHeight:1.55,marginTop:2}}>Cross-validated accuracy (R²) of six models on the same data, including a neural network. Gradient boosting performed best, so <b style={{color:TH.ink}}>LightGBM</b> powers the predictor.</div>
          <div style={{fontSize:11.5,color:TH.faint,letterSpacing:0.4,margin:"18px 0 8px"}}>PREDICTION-ERROR DISTRIBUTION</div>
          <div style={{display:"grid",gridTemplateColumns:"1fr 1fr",gap:14}} className="g2">
            {["Na","Li"].map(io=>(
              <div key={io}>
                <div style={{fontSize:12.5,fontWeight:700,color:io==="Na"?TH.am:TH.te,marginBottom:2}}>{io}⁺ · MAE {M[io].mae} dec</div>
                <div style={{height:190}}>
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={ENG.resid[io].map(([c,n])=>({c,n}))} margin={{top:6,right:8,left:0,bottom:6}}>
                      <CartesianGrid stroke={TH.line} strokeDasharray="3 3"/>
                      <XAxis dataKey="c" tick={{fill:TH.mut,fontSize:9}} stroke={TH.line} label={{value:"predicted − measured (decades)",position:"insideBottom",offset:-4,fill:TH.faint,fontSize:9.5}}/>
                      <YAxis tick={{fill:TH.mut,fontSize:9}} stroke={TH.line} width={30}/>
                      <Bar dataKey="n">{ENG.resid[io].map(([c],i)=><Cell key={i} fill={Math.abs(c)<=1?(io==="Na"?TH.am:TH.te):TH.sl}/>)}</Bar>
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </div>))}
          </div>
          <div style={{fontSize:11,color:TH.faint,marginTop:6}}>Both distributions centre near zero; bars within ±1 decade highlighted.</div>
        </Panel>
        <Panel>
          <Sec n="D" t="Summary"/>
          <table style={{width:"100%",borderCollapse:"collapse",fontSize:13.5}}>
            <thead><tr style={{color:TH.faint,fontSize:11,letterSpacing:1}}>
              <th style={{textAlign:"left",padding:"4px 8px"}}>ION</th><th style={{textAlign:"left",padding:"4px 8px"}}>GLASSES</th><th style={{textAlign:"left",padding:"4px 8px"}}>MEASUREMENTS</th><th style={{textAlign:"left",padding:"4px 8px"}}>CV R²</th><th style={{textAlign:"left",padding:"4px 8px"}}>RMSE</th><th style={{textAlign:"left",padding:"4px 8px"}}>MAE</th></tr></thead>
            <tbody>
              {["Na","Li"].map(io=>(<tr key={io} style={{borderTop:`1px solid ${TH.line}`}}>
                <td style={{padding:"9px 8px",fontWeight:800,color:io==="Na"?TH.am:TH.te}}>{io}⁺</td>
                <td style={{padding:"9px 8px"}}>{M[io].n_glass.toLocaleString()}</td>
                <td style={{padding:"9px 8px"}}>{M[io].n_meas.toLocaleString()}</td>
                <td style={{padding:"9px 8px",fontWeight:700}}>{M[io].r2_group}</td>
                <td style={{padding:"9px 8px"}}>{M[io].rmse} dec</td>
                <td style={{padding:"9px 8px"}}>{M[io].mae} dec</td></tr>))}
            </tbody>
          </table>
          <div style={{fontSize:11.5,color:TH.faint,marginTop:10}}>Model: LightGBM, separate per ion, element-level features (atomic fractions incl. F/Cl/Br/I/S + physicochemical descriptors). Data: open SciGlass (ODbL), curated to remove electronic conductors and replicate scatter. Screening tool, not a substitute for measurement.</div>
        </Panel>
      </div>
      ) : (
      <PhysicsTab at={at} ion={ion} log={log} T={T}/>
      )}
      <div style={{marginTop:22,borderTop:`1px solid ${TH.line}`,paddingTop:14,fontSize:11.5,color:TH.faint,lineHeight:1.6}}>by Siddiq Fadhil · Universiti Kebangsaan Malaysia · 2026 · trained on curated SciGlass data (ODbL) · runs locally in your browser.</div>
    </div>
    <style>{`@media(max-width:880px){.g{grid-template-columns:1fr !important}.g2{grid-template-columns:1fr !important}} input[type=range]{height:4px;border-radius:4px;background:${TH.line}} button:focus-visible{outline:2px solid ${TH.am};outline-offset:2px}`}</style>
  </div>);
}
function predSig(comps,ion,T){return evalM(ion,buildFeats(atomFrac(comps),ion,T));}
function heatColor(v){const t=Math.max(0,Math.min(1,(v+8)/6));const st=[[58,16,32],[192,86,92],[217,138,30],[240,208,96],[84,214,198]];const seg=t*(st.length-1),i=Math.min(Math.floor(seg),st.length-2),fr=seg-i;const c=st[i].map((x,k)=>Math.round(x+(st[i+1][k]-x)*fr));return `rgb(${c[0]},${c[1]},${c[2]})`;}
function anionSystems(ion){const O={[ion]:2,O:1},S={[ion]:2,S:1},SiO2={Si:1,O:2},B2O3={B:2,O:3},P2O5={P:2,O:5},P2S5={P:2,S:5},MF={[ion]:1,F:1},MI={[ion]:1,I:1};
  return [["Silicate",[[O,.3],[SiO2,.7]]],["Borate",[[O,.3],[B2O3,.7]]],["Phosphate",[[O,.5],[P2O5,.5]]],["Fluoride-doped",[[O,.4],[P2O5,.4],[MF,.2]]],["Iodide-doped",[[O,.4],[B2O3,.4],[MI,.2]]],["Thiophosphate",[[S,.7],[P2S5,.3]]],["Sulfide+iodide",[[S,.5],[P2S5,.3],[MI,.2]]]];}
function AnionMap({ion}){
  const data=React.useMemo(()=>anionSystems(ion).map(([name,cl])=>({name,sig:+predSig(cl.map(([a,fr])=>({atoms:a,frac:fr})),ion,293).toFixed(1)})).sort((a,b)=>a.sig-b.sig),[ion]);
  return <div style={{height:238}}><ResponsiveContainer width="100%" height="100%">
    <BarChart layout="vertical" data={data} margin={{top:4,right:24,left:4,bottom:4}}>
      <CartesianGrid stroke={TH.line} strokeDasharray="3 3"/>
      <XAxis type="number" domain={[-13,0]} tick={{fill:TH.mut,fontSize:9}} stroke={TH.line} label={{value:"log₁₀ σ @293K",position:"insideBottom",offset:-2,fill:TH.faint,fontSize:9}}/>
      <YAxis type="category" dataKey="name" tick={{fill:TH.mut,fontSize:9.5}} stroke={TH.line} width={92}/>
      <ReferenceLine x={-4} stroke={TH.te} strokeDasharray="5 3"/>
      <Bar dataKey="sig">{data.map((d,i)=><Cell key={i} fill={d.sig>-4?TH.te:d.sig>-6?TH.am:TH.ro}/>)}</Bar>
    </BarChart></ResponsiveContainer></div>;
}
function turbo(t){t=Math.max(0,Math.min(1,t));const st=[[48,18,59],[62,74,220],[38,180,220],[60,220,120],[180,220,40],[240,140,30],[180,20,20]];const seg=t*(st.length-1),i=Math.min(Math.floor(seg),st.length-2),fr=seg-i;const c=st[i].map((x,k)=>Math.round(x+(st[i+1][k]-x)*fr));return `rgb(${c[0]},${c[1]},${c[2]})`;}
function TernaryMap({ion}){
  const n=18,W=300,H=252,ox=22,oy=12;
  const M2S={[ion]:2,S:1},P2S5={P:2,S:5},MI={[ion]:1,I:1};
  const Ax=ox,Ay=oy+H,Bx=ox+W,By=oy+H,Cx=ox+W/2,Cy=oy;
  const XY=(a,b,c)=>[a*Ax+b*Bx+c*Cx,a*Ay+b*By+c*Cy];
  const cells=React.useMemo(()=>{
    const out=[];
    const sig=(a,b,c)=>predSig([{atoms:M2S,frac:a},{atoms:P2S5,frac:b},{atoms:MI,frac:c}],ion,293);
    for(let i=0;i<n;i++)for(let j=0;j<n-i;j++){
      const v1=[i/n,j/n],v2=[(i+1)/n,j/n],v3=[i/n,(j+1)/n];
      const ca=(v1[0]+v2[0]+v3[0])/3,cb=(v1[1]+v2[1]+v3[1])/3;
      out.push({pts:[v1,v2,v3].map(([a,b])=>XY(a,b,1-a-b)),v:sig(ca,cb,1-ca-cb)});
      if(j<n-i-1){
        const w1=[(i+1)/n,j/n],w2=[i/n,(j+1)/n],w3=[(i+1)/n,(j+1)/n];
        const da=(w1[0]+w2[0]+w3[0])/3,db=(w1[1]+w2[1]+w3[1])/3;
        out.push({pts:[w1,w2,w3].map(([a,b])=>XY(a,b,1-a-b)),v:sig(da,db,1-da-db)});
      }
    }
    return out;
  },[ion]);
  const col=v=>turbo((v+9)/7);
  return <svg viewBox={`0 0 ${W+44} ${H+40}`} style={{width:"100%",maxWidth:430,margin:"0 auto",display:"block"}}>
    {cells.map((c,k)=><polygon key={k} points={c.pts.map(p=>p[0].toFixed(1)+","+p[1].toFixed(1)).join(" ")} fill={col(c.v)} stroke={c.v>-4?"#fff":col(c.v)} strokeWidth={c.v>-4?0.5:0.3}/>)}
    <polygon points={`${Ax},${Ay} ${Bx},${By} ${Cx},${Cy}`} fill="none" stroke={TH.ink} strokeWidth="1.4"/>
    <text x={Ax-4} y={Ay+14} fontSize="11" fontWeight="700" fill={TH.ink} textAnchor="middle">{ion}₂S</text>
    <text x={Bx+4} y={By+14} fontSize="11" fontWeight="700" fill={TH.ink} textAnchor="middle">P₂S₅</text>
    <text x={Cx} y={Cy-3} fontSize="11" fontWeight="700" fill={TH.ink} textAnchor="middle">{ion}I</text>
  </svg>;
}
function DiscoveryMap(){
  const D=ENG.discovery,g=D.grid,nx=g.length,ny=g[0].length;
  const W=520,H=340,padL=48,padB=40,padT=10,padR=12;
  const iw=(W-padL-padR)/nx, ih=(H-padT-padB)/ny;
  const X=v=>padL+(v-D.xb[0])/(D.xb[1]-D.xb[0])*(W-padL-padR);
  const Y=v=>H-padB-(v-D.yb[0])/(D.yb[1]-D.yb[0])*(H-padT-padB);
  const col=v=>turbo((v+14)/13);
  return <div>
    <svg viewBox={`0 0 ${W} ${H}`} style={{width:"100%",height:330,background:TH.bg,borderRadius:10}}>
      {g.map((row,i)=>row.map((v,j)=> v==null?null:
        <rect key={i+"_"+j} x={padL+i*iw} y={H-padB-(j+1)*ih} width={iw+0.6} height={ih+0.6} fill={col(v)} stroke={v>-4?"#fff":"none"} strokeWidth={v>-4?0.4:0}/>))}
      {/* design arrow */}
      <defs><marker id="ah" markerWidth="8" markerHeight="8" refX="5" refY="3" orient="auto"><path d="M0,0 L6,3 L0,6 z" fill="#e0554f"/></marker></defs>
      <line x1={X(0.12)} y1={Y(0.82)} x2={X(0.45)} y2={Y(0.42)} stroke="#e0554f" strokeWidth="2.4" markerEnd="url(#ah)"/>
      <text x={X(0.30)} y={Y(0.66)} fill="#e0554f" fontSize="10.5" fontWeight="700" transform={`rotate(-30 ${X(0.30)} ${Y(0.66)})`}>design direction</text>
      {/* labels */}
      {D.labels.map((L,k)=>(<g key={k}>
        <circle cx={X(L.x)} cy={Y(L.y)} r="4.5" fill="#fff" stroke={TH.ink} strokeWidth="1"/>
        <text x={X(L.x)+6} y={Y(L.y)-4} fill="#fff" fontSize="9" fontWeight="700">{L.n}</text></g>))}
      {/* axes */}
      <text x={padL+(W-padL-padR)/2} y={H-6} fill={TH.mut} fontSize="11" textAnchor="middle">carrier fraction  x_c  →</text>
      <text x={14} y={padT+(H-padT-padB)/2} fill={TH.mut} fontSize="11" textAnchor="middle" transform={`rotate(-90 14 ${padT+(H-padT-padB)/2})`}>cation/anion radius ratio  r₊/r₋  →</text>
      <text x={padL} y={H-padB+13} fill={TH.faint} fontSize="8">0</text>
      <text x={W-padR} y={H-padB+13} fill={TH.faint} fontSize="8" textAnchor="end">0.5</text>
    </svg>
  </div>;
}
function DesignMap({ion}){
  const nx=22,ny=15,M2S={[ion]:2,S:1},P2S5={P:2,S:5},MI={[ion]:1,I:1};
  const {cells,best}=React.useMemo(()=>{const cells=[];let best={v:-99,x:0,y:0};
    for(let j=0;j<ny;j++){const y=j/(ny-1)*0.32;
      for(let i=0;i<nx;i++){const x=0.35+i/(nx-1)*0.43,p=1-x-y;
        if(p<0.05){cells.push(null);continue;}
        const v=predSig([{atoms:M2S,frac:x},{atoms:P2S5,frac:p},{atoms:MI,frac:y}],ion,293);
        cells.push({i,j,v,sup:v>-4}); if(v>best.v)best={v,x,y};}}
    return {cells,best};},[ion]);
  const W=360,H=210,pad=30,cw=(W-pad-4)/nx,ch=(H-pad-14)/ny;
  return <div>
    <svg viewBox={`0 0 ${W} ${H}`} style={{width:"100%",height:220}}>
      {cells.map((c,k)=>c&&<rect key={k} x={pad+c.i*cw} y={H-pad-(c.j+1)*ch} width={cw+0.6} height={ch+0.6} fill={heatColor(c.v)} stroke={c.sup?"#fff":"none"} strokeWidth={c.sup?0.5:0}/>)}
      <text x={pad+(W-pad)/2} y={H-4} fontSize="9" fill={TH.mut} textAnchor="middle">{ion}₂S content (mol%) →</text>
      <text x={9} y={(H-14)/2} fontSize="9" fill={TH.mut} textAnchor="middle" transform={`rotate(-90 9 ${(H-14)/2})`}>{ion}I (mol%) →</text>
    </svg>
    <div style={{fontSize:11.5,color:TH.mut,marginTop:4,lineHeight:1.5}}>Best recipe found: <b style={{color:TH.ink}}>{Math.round(best.x*100)} {ion}₂S·{Math.round((1-best.x-best.y)*100)} P₂S₅·{Math.round(best.y*100)} {ion}I</b> → <b style={{color:TH.te,fontFamily:"ui-monospace,monospace"}}>{Math.pow(10,best.v).toExponential(1)} S/cm</b>. White-edged cells are superionic (>10⁻⁴).</div>
  </div>;
}
function IonHopViz({log,ion}){
  const cols=10,rows=6,sx=360/(cols+1),sy=200/(rows+1);
  const px=c=>(c+1)*sx, py=r=>(r+1)*sy;
  const init=React.useMemo(()=>Array.from({length:11},()=>({c:Math.floor(Math.random()*cols),r:Math.floor(Math.random()*rows)})),[]);
  const [ions,setIons]=React.useState(init);
  const period=log==null?3500:Math.max(150,Math.min(3500,150*Math.pow(10,(-3-log)*0.2)));
  React.useEffect(()=>{
    const id=setInterval(()=>setIons(prev=>prev.map(p=>{
      if(Math.random()>0.72) return p;
      const d=[[1,0],[-1,0],[0,1],[0,-1]][Math.floor(Math.random()*4)];
      return {c:Math.max(0,Math.min(cols-1,p.c+d[0])),r:Math.max(0,Math.min(rows-1,p.r+d[1]))};
    })),period);
    return ()=>clearInterval(id);
  },[period]);
  const ic=ion==="Na"?TH.am:TH.te;
  const tr=Math.min(0.38,period/1000*0.6);
  const reg=log==null?"":log>-4?"superionic — fast-ion transport":log>-6?"intermediate":"poor conductor — ions nearly frozen";
  const spd=log==null?"":log>-4?"rapidly":log>-6?"slowly":"barely";
  const rc=log==null?TH.mut:log>-4?TH.te:log>-6?TH.am:TH.ro;
  return <div>
    <svg viewBox="0 0 360 200" style={{width:"100%",height:216,background:TH.bg,borderRadius:12,border:`1px solid ${TH.line}`}}>
      {Array.from({length:rows}).map((_,r)=>Array.from({length:cols}).map((_,c)=>(
        <g key={c+"_"+r}>
          {c<cols-1&&<line x1={px(c)} y1={py(r)} x2={px(c+1)} y2={py(r)} stroke={TH.line} strokeWidth="1"/>}
          {r<rows-1&&<line x1={px(c)} y1={py(r)} x2={px(c)} y2={py(r+1)} stroke={TH.line} strokeWidth="1"/>}
          <circle cx={px(c)} cy={py(r)} r="2" fill={TH.faint}/>
        </g>)))}
      {ions.map((p,i)=>(
        <circle key={i} cx={px(p.c)} cy={py(p.r)} r="6.5" fill={ic} opacity="0.92"
          style={{transition:`cx ${tr}s ease, cy ${tr}s ease`}}/>))}
    </svg>
    <div style={{fontSize:12.5,color:TH.mut,marginTop:9,lineHeight:1.55}}>
      {log==null?"Build a glass in the Predictor tab to watch its ions move.":
      <>At your predicted σ = <b style={{color:ic,fontFamily:"ui-monospace,monospace"}}>{Math.pow(10,log).toExponential(1)} S cm⁻¹</b>, {ion}⁺ ions hop <b style={{color:TH.ink}}>{spd}</b> between network sites — <b style={{color:rc}}>{reg}</b>. The dots are mobile carriers; the grid is the rigid former network. Higher conductivity means more frequent hops.</>}
    </div>
  </div>;
}
function RegimeBar({log}){const lo=-12,hi=0;const pct=v=>Math.max(0,Math.min(100,(v-lo)/(hi-lo)*100));
  return <div><div style={{position:"relative",height:30,borderRadius:8,overflow:"hidden",display:"flex"}}>
    <div style={{width:pct(-6)+"%",background:TH.ro+"44"}}/><div style={{width:(pct(-4)-pct(-6))+"%",background:TH.am+"44"}}/><div style={{width:(100-pct(-4))+"%",background:TH.te+"44"}}/>
    {log!=null&&<div style={{position:"absolute",left:pct(log)+"%",top:-3,bottom:-3,width:2.5,background:TH.ink}}/>}
    {log!=null&&<div style={{position:"absolute",left:`calc(${pct(log)}% - 18px)`,top:-17,fontSize:9.5,color:TH.ink,fontWeight:700}}>your glass</div>}
  </div>
  <div style={{display:"flex",fontSize:10,color:TH.faint,marginTop:4}}><div style={{width:pct(-6)+"%"}}>Poor &lt;10⁻⁶</div><div style={{width:(pct(-4)-pct(-6))+"%"}}>Intermediate</div><div style={{width:(100-pct(-4))+"%",color:TH.te}}>Superionic &gt;10⁻⁴ S cm⁻¹</div></div></div>;}
function PhysicsTab({at,ion,log,T}){
  const clsOf=a=>a.sul?"chalcogenide":a.hal?"halide":"oxide";
  const col={oxide:TH.ro,halide:TH.te,chalcogenide:TH.sl};
  const byc={oxide:[],halide:[],chalcogenide:[]};
  ENG.analogs.forEach((a,i)=>{byc[clsOf(a)].push({x:a.s,y:((i*53)%100)/100});});
  const supFrac=k=>{const arr=ENG.analogs.filter(a=>clsOf(a)===k);return arr.length?Math.round(100*arr.filter(a=>a.s>-4).length/arr.length):0;};
  return (<div style={{display:"flex",flexDirection:"column",gap:16,marginTop:8}}>
    <Panel>
      <Sec n="P1" t="Conduction regimes in glass electrolytes"/>
      <div style={{marginTop:6,marginBottom:10}}><RegimeBar log={log}/></div>
      <div style={{fontSize:13,color:TH.mut,lineHeight:1.6}}>Ionic conductivity spans ~15 orders of magnitude. A <b style={{color:TH.te}}>superionic</b> (fast-ion) glass reaches σ &gt; 10⁻⁴ S cm⁻¹ at room temperature — the band a solid electrolyte must enter to be battery-useful (target ≥ 10⁻³). Below 10⁻⁶ the glass is effectively an insulator on battery timescales. The marker shows where the glass you built in the Predictor tab currently sits.</div>
    </Panel>
    <Panel>
      <Sec n="P2" t="Where our library sits (measured, 293 K)"/>
      <div style={{height:300}}>
        <ResponsiveContainer width="100%" height="100%">
          <ScatterChart margin={{top:10,right:16,left:6,bottom:16}}>
            <CartesianGrid stroke={TH.line} strokeDasharray="3 3"/>
            <XAxis type="number" dataKey="x" domain={[-14,0]} tick={{fill:TH.mut,fontSize:10}} stroke={TH.line} label={{value:"log₁₀ σ at 293 K  (S cm⁻¹)",position:"insideBottom",offset:-5,fill:TH.faint,fontSize:11}}/>
            <YAxis type="number" dataKey="y" domain={[-0.1,1.1]} hide/>
            <ReferenceLine x={-4} stroke={TH.te} strokeDasharray="5 4" label={{value:"superionic",fill:TH.te,fontSize:10,position:"top"}}/>
            <ReferenceLine x={-6} stroke={TH.ro} strokeDasharray="5 4" label={{value:"poor",fill:TH.ro,fontSize:10,position:"top"}}/>
            {["oxide","halide","chalcogenide"].map(k=><Scatter key={k} name={k} data={byc[k]} fill={col[k]} fillOpacity={0.6}/>)}
            {log!=null&&<Scatter name="your glass" data={[{x:log,y:0.5}]} fill={TH.ink} shape="star"/>}
          </ScatterChart>
        </ResponsiveContainer>
      </div>
      <div style={{display:"flex",gap:16,flexWrap:"wrap",fontSize:12,marginTop:4}}>
        <span style={{color:col.oxide}}>● oxide — {supFrac("oxide")}% superionic</span>
        <span style={{color:col.halide}}>● halide — {supFrac("halide")}% superionic</span>
        <span style={{color:col.chalcogenide}}>● sulfide/selenide — {supFrac("chalcogenide")}% superionic</span>
      </div>
      <div style={{fontSize:11.5,color:TH.faint,marginTop:6}}>Real room-temperature measurements from the curated set. Oxides cluster in the poor/intermediate bands; sulfide and iodide glasses populate the superionic band — the physical reason they dominate solid-electrolyte research.</div>
    </Panel>
    <Panel>
      <Sec n="P3" t="Ion transport in your glass"/>
      <IonHopViz log={log} ion={ion}/>
    </Panel>
    <Panel>
      <Sec n="P4" t="Materials-discovery map — the physics of superionic design"/>
      <DiscoveryMap/>
      <div style={{fontSize:12.5,color:TH.mut,lineHeight:1.6,marginTop:10}}>
        Every glass is placed on two dimensionless axes that govern transport. Conductivity is <b style={{color:TH.ink}}>σ = n q μ</b>, so it rises with carrier density n ∝ the carrier fraction x_c (horizontal). Mobility is Arrhenius, <b style={{color:TH.ink}}>σT = σ₀ e^(−Eₐ/k_BT)</b>, and the barrier Eₐ <b style={{color:TH.ink}}>falls as r₊/r₋ decreases</b> — a small cation in a large, soft, polarizable anion framework sees shallower Coulomb traps and wider bottlenecks. So the <b style={{color:TH.te}}>superionic corner</b> (white-edged cells, &gt;10⁻⁴ S cm⁻¹) sits at high carrier fraction and low radius ratio: lithium sulfide/iodide glasses (Li-S, Li-I). Oxides of large cation and small anion (Na-O, K-O) sit in the poor high-ratio region. The <b style={{color:"#e0554f"}}>arrow</b> is the design direction — raise carrier content, enlarge and soften the anion.
      </div>
      <div style={{fontSize:11,color:TH.faint,marginTop:8,lineHeight:1.5}}>Colour is median measured room-temperature conductivity of the curated glasses; empty cells are unpopulated regions.</div>
    </Panel>
  </div>);
}
function Pipeline(){
  const steps=[["SciGlass DB","422,949 glasses"],["Curate","Li/Na · O/F/Cl/Br/I/S · remove electronic · denoise"],["Features","atomic % + physicochemical + temperature"],["LightGBM","separate Na⁺ / Li⁺"],["Prediction","log₁₀ σ(T)"]];
  return <div style={{display:"flex",alignItems:"stretch",flexWrap:"wrap"}}>
    {steps.map((s,i)=>(<React.Fragment key={i}>
      <div style={{flex:"1 1 150px",background:TH.p2,border:`1px solid ${TH.line}`,borderTop:`3px solid ${i===3?TH.am:TH.sl}`,borderRadius:10,padding:"12px 12px"}}>
        <div style={{fontSize:13,fontWeight:800}}>{s[0]}</div><div style={{fontSize:11.5,color:TH.mut,marginTop:4,lineHeight:1.4}}>{s[1]}</div></div>
      {i<steps.length-1&&<div style={{display:"flex",alignItems:"center",color:TH.faint,fontSize:20,padding:"0 4px"}}>→</div>}
    </React.Fragment>))}
  </div>;
}
const Panel=({children})=><div style={{background:TH.panel,border:`1px solid ${TH.line}`,borderRadius:15,padding:"16px 17px 18px"}}>{children}</div>;
const Sec=({n,t})=><div style={{display:"flex",alignItems:"center",gap:9,marginBottom:12}}><span style={{fontFamily:"ui-monospace,monospace",fontSize:12,fontWeight:700,color:TH.am}}>{n}</span><span style={{fontSize:14,fontWeight:700}}>{t}</span></div>;
const Metric=({l,v,u})=><div style={{background:TH.p2,borderRadius:10,padding:"10px 11px"}}><div style={{fontSize:10,color:TH.faint,textTransform:"uppercase",letterSpacing:.3}}>{l}</div><div style={{marginTop:3}}><span style={{fontSize:19,fontWeight:800}}>{v}</span><span style={{fontSize:10,color:TH.faint,marginLeft:4}}>{u}</span></div></div>;
const Seg=({label,opts,val,set})=><div style={{display:"flex",alignItems:"center",gap:6}}><span style={{fontSize:11,color:TH.faint}}>{label}</span><div style={{display:"flex",gap:3,background:TH.bg,borderRadius:8,padding:3}}>{opts.map(([v,l])=><button key={v} onClick={()=>set(v)} style={{...btn(val===v?TH.am:"transparent",val===v?"#241a06":TH.mut,700),padding:"4px 9px",fontSize:12}}>{l}</button>)}</div></div>;
const CATCOL={oxide:TH.ro,fluoride:TH.te,halide:TH.te,chalcogenide:TH.sl,nitride:TH.am};
const sub=(x)=>x.replace(/\d/g,d=>"₀₁₂₃₄₅₆₇₈₉"[+d]);
function ionVolAvg(at){let v=0;for(const e in at){const p=P[e];if(p)v+=at[e]*(4/3*Math.PI*p.r*p.r*p.r);}return v;}
function diffCoef(logs,at,ion,T){const c=at[ion]||0;if(c<=0||logs==null)return null;const V=ionVolAvg(at);if(V<=0)return null;const nC=(1e24/V)*c*1e6;const q=1.602176634e-19,kB=1.380649e-23;return (Math.pow(10,logs)*100)*kB*T/(nC*q*q)*1e4;}
function condScore(logs){const S=ENG.score;const q=S.pct_logsig,p=S.pct_p;if(logs<=q[0])return 0;if(logs>=q[q.length-1])return 100;for(let i=1;i<q.length;i++){if(logs<=q[i]){const t=(logs-q[i-1])/((q[i]-q[i-1])||1);return Math.round(p[i-1]+t*(p[i]-p[i-1]));}}return 100;}
function condGrade(logs){for(const gg of ENG.score.grades){const n=gg[0],lo=gg[1],hi=gg[2];if((lo==null||logs>lo)&&(hi==null||logs<=hi))return n;}return "Poor";}
const GRADECOL={Superionic:"#0f9d8f",Fast:"#3fae6b",Moderate:"#d98a1e",Poor:"#c77b4a",Insulating:"#c0565c"};
function btn(bg,fg,w){return{background:bg,color:fg,border:`1px solid ${TH.line}`,borderRadius:8,padding:"6px 10px",fontSize:12.5,cursor:"pointer",fontWeight:w||600};}
