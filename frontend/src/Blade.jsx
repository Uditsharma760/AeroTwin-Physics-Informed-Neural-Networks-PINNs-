import React,{useEffect,useRef,useState} from 'react'
import * as T from 'three'
import {OrbitControls} from 'three/examples/jsm/controls/OrbitControls.js'
import {RotateCcw,Grid3X3,Plus,Minus,Move3d} from 'lucide-react'
import data from './data.json'

const palette=['#4431cd','#176bff','#00bdff','#0ce3ca','#b8ee5a','#ffb61f','#ff5924','#d71640']
const stops=palette.map(c=>new T.Color(c))
const world=([x,y,z])=>new T.Vector3(x-.03,z-.5,.04-y)
function paint(v,c){
  const f=T.MathUtils.clamp((v-380)/500,0,1)*7
  const i=Math.min(6,Math.floor(f))
  return c.copy(stops[i]).lerp(stops[i+1],f-i)
}

// Use the same camera and triangles when hardware rendering is unavailable.
function fallback(ctx,cam,colors,wire){
  const {width:w,height:h}=ctx.canvas
  ctx.clearRect(0,0,w,h)
  const pts=data.vertices.map(a=>{
    const p=world(a).project(cam)
    return [(p.x+1)*w/2,(1-p.y)*h/2,p.z]
  })
  const triangles=[]
  for(let i=0;i<data.faces.length;i+=3){
    const [a,b,c]=data.faces.slice(i,i+3)
    triangles.push([a,b,c,pts[a][2]+pts[b][2]+pts[c][2]])
  }
  const col=new T.Color()
  triangles.sort((a,b)=>b[3]-a[3]).forEach(([a,b,c])=>{
    ctx.beginPath()
    ctx.moveTo(pts[a][0],pts[a][1])
    for(const i of [b,c])ctx.lineTo(pts[i][0],pts[i][1])
    ctx.closePath()
    ctx.fillStyle=col.fromBufferAttribute(colors,a).getStyle()
    ctx.strokeStyle=wire?'#14273f88':ctx.fillStyle
    ctx.fill()
    ctx.stroke()
  })
}

export default function Blade({values,probe}){
  const mount=useRef(),api=useRef(),label=useRef(),marker=useRef()
  const [wire,setWire]=useState(true)
  const high=Math.max(...values)
  const index=values.indexOf(high)
  useEffect(()=>{
    const host=mount.current
    const scene=new T.Scene()
    const cam=new T.PerspectiveCamera(32,1,.01,30)
    cam.up.set(-.32,1,0).normalize()
    cam.position.set(1.08,.84,2.12)
    const canvas=document.createElement('canvas')
    const gl=canvas.getContext('webgl2',{antialias:true,alpha:true})
    const renderer=gl?new T.WebGLRenderer({canvas,context:gl,alpha:true,antialias:true}):null
    const ctx=gl?null:canvas.getContext('2d')
    host.appendChild(canvas)
    const controls=new OrbitControls(cam,canvas)
    controls.enablePan=false
    controls.minDistance=.85
    controls.maxDistance=5
    controls.saveState()
    const geo=new T.BufferGeometry().setFromPoints(data.vertices.map(world))
    geo.setIndex(data.faces)
    const colors=new T.BufferAttribute(new Float32Array(data.vertices.length*3),3)
    geo.setAttribute('color',colors)
    const solid=new T.MeshBasicMaterial({vertexColors:true,side:T.DoubleSide,polygonOffset:true,polygonOffsetFactor:1,polygonOffsetUnits:1})
    const grid=new T.MeshBasicMaterial({wireframe:true,transparent:true,opacity:.145,color:0x06142a})
    const overlay=new T.Mesh(geo,grid)
    scene.add(new T.Mesh(geo,solid),overlay)
    let peak=0,sensor=0
    function position(el,point){
      const p=world(point).project(cam)
      el.style.left=(p.x+1)*50+'%'
      el.style.top=(1-p.y)*50+'%'
    }
    function render(){
      cam.updateMatrixWorld()
      if(renderer)renderer.render(scene,cam)
      else fallback(ctx,cam,colors,overlay.visible)
      position(label.current,data.vertices[peak])
      position(marker.current,data.locations[sensor])
    }
    controls.addEventListener('change',render)
    function resize(){
      const w=host.clientWidth,h=host.clientHeight
      cam.aspect=w/h
      cam.fov=cam.aspect<1?40:32
      cam.updateProjectionMatrix()
      if(renderer){
        renderer.setPixelRatio(Math.min(devicePixelRatio,2))
        renderer.setSize(w,h)
      } else {canvas.width=w;canvas.height=h}
      render()
    }
    const observer=new ResizeObserver(resize)
    observer.observe(host)
    api.current={
      reset(){controls.reset();render()},
      zoom(factor){cam.position.setLength(T.MathUtils.clamp(cam.position.length()*factor,.85,5));controls.update();render()},
      update(field,i,s,visible){
        peak=i;sensor=s;overlay.visible=visible
        const c=new T.Color()
        field.forEach((v,k)=>{paint(v/10,c);colors.setXYZ(k,c.r,c.g,c.b)})
        colors.needsUpdate=true
        render()
      }
    }
    resize()
    return ()=>{observer.disconnect();controls.dispose();geo.dispose();solid.dispose();grid.dispose();renderer?.dispose();canvas.remove()}
  },[])
  useEffect(()=>{api.current.update(values,index,probe,wire)},[values,index,probe,wire])
  return <div className="stage">
    <div className="mount" ref={mount} aria-label="3D blade, drag to rotate"/>
    <div className="pin hot" ref={label}><span>Peak {(high/10).toFixed(1)} °C</span></div>
    <div className="pin probe" ref={marker}><span>S0{probe+1}</span></div>
    <div className="topline"><span className="eyebrow"><Move3d size={17}/> SURFACE TEMPERATURE</span>
    <button className={wire?'active':''} aria-pressed={wire} onClick={()=>setWire(!wire)}><Grid3X3 size={15}/>Mesh</button></div>
    <div className="tools">
      <button title="Zoom in" onClick={()=>api.current.zoom(.85)}><Plus/></button>
      <button title="Zoom out" onClick={()=>api.current.zoom(1.18)}><Minus/></button>
      <button title="Reset view" onClick={()=>api.current.reset()}><RotateCcw/></button>
    </div>
    <div className="legend"><div style={{background:'linear-gradient(90deg,'+palette.join(',')+')'}}/>
    <section>{[380,505,630,755,880].map(v=><span key={v}>{v}</span>)}<b>°C</b></section></div>
    <div className="hint">Drag to rotate · Scroll to zoom</div>
  </div>
}
