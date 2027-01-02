import React,{useState,useEffect} from 'react'
import {createRoot} from 'react-dom/client'
import {Play,Pause,Download,Box,ChartNoAxesCombined,Activity,Thermometer,RotateCcw,Radio,ArrowUpRight,Crosshair,X} from 'lucide-react'
import data from './data.json'
import audit from '../../results/week3.json'
import {constrained} from './thermal.js'
import Blade from './Blade'
import {sampleSurface,vertexSelection} from './inspection.js'
import './style.css'

const {times,stats,readings}=data
const curves=data.locations.map(p=>times.map(t=>constrained(p,t,audit)))
const end=times.length-1
function exportCSV(values,t,hard){
  const rows=data.vertices.map((p,i)=>[...p,t,values[i]/10].join(','))
  const url=URL.createObjectURL(new Blob([['x,y,z,time_s,temperature_C',...rows].join('\n')],{type:'text/csv'}))
  const a=document.createElement('a')
  a.href=url
  a.download='AeroTwin-'+(hard?'RBF-':'PINN-')+t+'s.csv'
  a.click()
  setTimeout(()=>URL.revokeObjectURL(url),2000)
}

function Plot({probe,step,probes}){
  const curve=probes[probe],obs=readings[probe]
  const low=Math.floor((Math.min(...curve,...obs)-3)/10)*10
  const high=Math.ceil((Math.max(...curve,...obs)+3)/10)*10
  const x=i=>34+258*i/end,y=v=>10+106*(high-v)/(high-low)
  const line=curve.map((v,i)=>x(i)+','+y(v)).join(' ')
  return <svg className="plot" viewBox="0 0 302 142" role="img" aria-label="Predicted temperature and synthetic observations over 20 seconds">
    <defs><linearGradient id="fade" x2="0" y2="1"><stop stopColor="#31dbc9" stopOpacity=".25"/><stop offset="1" stopColor="#31dbc9" stopOpacity="0"/></linearGradient></defs>
    {[low,(low+high)/2,high].map(v=><g key={v}><text x="0" y={y(v)+4}>{v}°</text><path d={'M34 '+y(v)+'h258'} stroke="#2b3b50" strokeDasharray="4 3"/></g>)}
    {[0,5,10,15,20].map(t=><text key={t} x={x(t*2)} y="137" textAnchor="middle">{t}s</text>)}
    <polygon points={'34,116 '+line+' 292,116'} fill="url(#fade)"/>
    <polyline points={line} fill="none" stroke="#45e2d1" strokeWidth="2"/>
    {obs.map((v,i)=><circle key={i} cx={x(i*5)} cy={y(v)} r="3" fill="#ffb360"/>)}
    <path stroke="#8fabbb" strokeDasharray="3 3" d={'M'+x(step)+' 6v112'}/>
    <circle cx={x(step)} cy={y(curve[step])} r="4" fill="#40e0cd" stroke="white" strokeWidth="1.5"/>
  </svg>
}

function Evaluation(){
  const rows=[['Mean absolute error','mae_C'],['Root mean square error','rmse_C'],['95th percentile absolute error','p95_C'],['Largest absolute error','max_C'],['Heat residual RMS','residual_rms']]
  return <article className="card evaluation">
    <div className="eyebrow">WEEK 3 · PHYSICS AUDIT</div>
    <h2>Can the model predict inside an unseen region?</h2>
    <p>The constrained network learned from {audit.initial} initial values and {audit.sensor_readings} synthetic readings outside the 60–85% span band. The test sampled {audit.metrics.count.toLocaleString('en-US')} new points inside it.</p>
    <div className="auditline">
      <div><small>Temperature RMSE</small><strong>{audit.metrics.rmse_C.toFixed(4)} °C</strong></div>
      <div><small>Largest absolute heat residual</small><strong>{audit.metrics.max_abs_residual.toExponential(2)}</strong></div>
    </div>
    <p>The affine term and the diffusing Gaussian each satisfy the heat equation by construction. This result assumes a known diffusivity and a matching synthetic heat source profile. The mathematical identity applies to the continuous model. Mesh interpolation and rounding introduce display error.</p>
    <h3>Original PINN benchmark</h3>
    <h2 className="earlier">Physics loss reduced RMSE by {((1-stats.pinn.rmse_C/stats.baseline.rmse_C)*100).toFixed(1)}%</h2>
    <p>Both networks used the same 72 synthetic readings, 512 initial values and 1,024 boundary values. Only the PINN used the heat equation at 8,192 interior points.</p>
    <table><thead><tr><th>Metric</th><th>Baseline</th><th>PINN</th></tr></thead>
    <tbody>{rows.map(([label,k])=><tr key={k}><td>{label}</td>{[stats.baseline,stats.pinn].map((d,i)=><td key={i}>{k==='residual_rms'?d[k].toFixed(5):d[k].toFixed(2)+' °C'}</td>)}</tr>)}</tbody></table>
    <p>Test set of {stats.test_count.toLocaleString('en-US')} independent points within the same simulated blade and time interval. Residuals are dimensionless. This single run measures interpolation under known conditions.</p>
    <h3>Model assumptions</h3><p>DeepXDE and PyTorch fit a 4–48–48–48–1 network with tanh activations over {stats.steps.toLocaleString('en-US')} steps. The normalized heat equation uses constant diffusivity α = {stats.alpha}. The separate flow experiment does not drive the thermal field.</p>
    <p>Stress is an illustrative uniaxial estimate under full restraint, using E = 180 GPa, thermal expansion = 12 × 10⁻⁶ /°C and a 400 °C reference. Actual blade stresses require material and mechanical boundary data.</p>
  </article>
}

function Inspection({sample,seconds,onPeak,onClear}){
  return <section className="inspection-panel" aria-label="Surface inspection">
    <div className="inspection-heading">
      <h3><Crosshair/>Surface inspection</h3>
      <div className="inspection-actions">
        <button onClick={onPeak}>Inspect peak</button>
        <button onClick={onClear} disabled={!sample}><X size={14}/>Clear</button>
      </div>
    </div>
    {sample?<div className="inspection-reading">
      <div><small>Interpolated temperature · {seconds.toFixed(1)} s</small>
        <strong data-testid="inspection-temperature">{sample.temperature.toFixed(1)} <em>°C</em></strong></div>
      <div className="inspection-coordinates" data-testid="inspection-coordinates">
        {['x','y','z'].map((axis,i)=><span key={axis}><small>{axis}</small><b>{sample.point[i].toFixed(4)}</b></span>)}
        <span><small>Span</small><b>{(sample.point[2]*100).toFixed(1)}%</b></span>
      </div>
    </div>:<p>Click or tap the blade to inspect any visible surface point.</p>}
    {sample&&<small className="inspection-note">Normalized coordinates · Linear interpolation of the current mesh values</small>}
  </section>
}

function App(){
  const [tab,setTab]=useState(0),[step,setStep]=useState(0),[run,setRun]=useState(false)
  const [probe,setProbe]=useState(5),[speed,setSpeed]=useState(1)
  const [live,setLive]=useState(null)
  const [hard,setHard]=useState(true)
  const [selection,setSelection]=useState(null)
  const probes=hard?curves:data.probes
  const field=React.useMemo(()=>hard?data.vertices.map(p=>Math.round(10*constrained(p,times[step],audit))):null,[hard,step])
  useEffect(()=>{
    if(!run)return
    if(step===end){setRun(false);return}
    const id=setTimeout(()=>setStep(step+1),500/speed)
    return ()=>clearTimeout(id)
  },[step,run,speed])
  useEffect(()=>{
    if(hard||location.port!=='8765')return
    const ac=new AbortController()
    fetch('/api/field?seconds='+times[step],{signal:ac.signal}).then(r=>r.json()).then(v=>{
      if(!ac.signal.aborted&&v.length===data.vertices.length)setLive({step,v})
    }).catch(()=>setLive(null))
    return ()=>ac.abort()
  },[step,hard])
  const online=!hard&&live?.step===step
  const values=hard?field:online?live.v:data.values[step],t=times[step]
  const peak=Math.max(...values)/10,min=Math.min(...values)/10
  const sample=selection?sampleSurface(data,selection,values):null
  return <>
    <header><section className="bar">
      <div className="brand"><svg width="34" height="34" viewBox="0 0 40 40">{Array.from({length:9},(_,i)=><path key={i} transform={'rotate('+i*40+' 20 20)'} d="M20 15Q19 8 8 6Q13 1 19 1Q26 7 23 15Z" fill="#4be0cc"/>)}</svg>AeroTwin</div>
      <nav>{['Simulation','Evaluation'].map((v,i)=><button key={v} className={tab===i?'chosen':''} onClick={()=>{setTab(i);setRun(false)}}>{i?<ChartNoAxesCombined/>:<Box/>}{v}</button>)}</nav>
      <div className="status"><i/>{hard?'Heat kernel':online?'Local inference':'Model replay'}</div>
    </section></header>
    <main><div className="head"><div><h1>{tab?'Model evaluation':'Turbine blade analysis'}</h1>
    <div className="sub">Transient heat conduction <span>/</span> Synthetic benchmark</div></div>
    {!tab&&<div className="actions"><select aria-label="Temperature model" value={hard?'hard':'soft'} onChange={e=>setHard(e.target.value==='hard')}>
      <option value="hard">Week 3 · Constrained</option><option value="soft">Original PINN</option>
    </select><button className="export" onClick={()=>exportCSV(values,t,hard)}><Download/> Export CSV</button></div>}</div>
    {tab?<Evaluation/>:<div className="layout">
    <article className="card viewport"><Blade values={values} probe={probe} selectedPoint={sample?.point??null} onSelect={setSelection}/>
    <div className="playback"><button className="play" title={run?'Pause':'Play'} onClick={()=>{if(step===end)setStep(0);setRun(!run)}}>{run?<Pause/>:<Play fill="currentColor"/>}</button>
    <button title="Rewind" onClick={()=>{setStep(0);setRun(false)}}><RotateCcw/></button>
    <b>{t.toFixed(1)} s</b><input aria-label="Time" type="range" min="0" max={end} value={step} onChange={e=>{setRun(false);setStep(+e.target.value)}} style={{'--at':step/end*100+'%'}}/>
    <span>20 s</span><select aria-label="Speed" value={speed} onChange={e=>setSpeed(+e.target.value)}>{[.5,1,2,4].map(v=><option key={v} value={v}>{v}×</option>)}</select></div>
    <Inspection sample={sample} seconds={t} onPeak={()=>setSelection(vertexSelection(values.indexOf(Math.max(...values))))} onClear={()=>setSelection(null)}/>
    </article>
    <aside>
      <article className="card panel"><h3><Thermometer/>Thermal overview</h3>
      <div className="pair">{[['Peak',peak],['Minimum',min]].map(([n,v])=><div key={n}><small>{n}</small><strong>{v.toFixed(1)} <em>°C</em></strong></div>)}</div>
      <div className="row"><span>Temperature range</span><b>{(peak-min).toFixed(1)} °C</b></div>
      <div className="row"><span>Peak stress estimate</span><b>{(2.16*(peak-400)).toFixed(0)} MPa</b></div>
      <button className="link" onClick={()=>{setRun(false);setTab(1)}}>Full restraint assumption <ArrowUpRight/></button>
      </article>
      <article className="card panel sensor"><h3><Radio/>Sensor history<select aria-label="Sensor" value={probe} onChange={e=>setProbe(+e.target.value)}>{readings.map((_,i)=><option key={i} value={i}>S0{i+1}</option>)}</select></h3>
      <div className="pred"><strong>{probes[probe][step].toFixed(1)} <em>°C</em></strong>at {t.toFixed(1)} s</div>
      <Plot probes={probes} probe={probe} step={step}/>
      <div className="keys"><i/>Prediction<i/>Synthetic reading</div></article>
    </aside></div>}
    <footer><Activity size={15}/> {hard?'Constrained RBF':'Original PINN'} <span>/</span> {data.vertices.length.toLocaleString('en-US')} vertices <span>/</span> {(data.faces.length/3).toLocaleString('en-US')} triangles</footer>
    </main>
  </>
}
createRoot(document.getElementById('root')).render(<App/>)
