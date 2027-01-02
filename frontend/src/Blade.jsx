import React,{useEffect,useRef,useState} from 'react'
import * as T from 'three'
import {OrbitControls} from 'three/examples/jsm/controls/OrbitControls.js'
import {RotateCcw,Grid3X3,Plus,Minus,Move3d} from 'lucide-react'
import data from './data.json'

import {palette,ticks,rgb,colorAt,vertexShader,fragmentShader} from './thermal.js'
import {world,pickSurface} from './inspection.js'

// Use the same camera and triangles when hardware rendering is unavailable.
function fallback(ctx,cam,temps,wire){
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

  triangles.sort((a,b)=>b[3]-a[3]).forEach(([a,b,c])=>{
    ctx.beginPath()
    ctx.moveTo(pts[a][0],pts[a][1])
    for(const i of [b,c])ctx.lineTo(pts[i][0],pts[i][1])
    ctx.closePath()
    ctx.fillStyle='rgb('+colorAt((temps.getX(a)+temps.getX(b)+temps.getX(c))/3).join(',')+')'
    ctx.strokeStyle=wire?'#14273f88':ctx.fillStyle
    ctx.fill()
    ctx.stroke()
  })
}

export default function Blade({values,probe,selectedPoint,onSelect}){
  const mount=useRef(),api=useRef(),label=useRef(),marker=useRef(),inspection=useRef()
  const [wire,setWire]=useState(false)
  const [approx,setApprox]=useState(false)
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
    setApprox(!gl)
    const ctx=gl?null:canvas.getContext('2d')
    host.appendChild(canvas)
    const controls=new OrbitControls(cam,canvas)
    controls.enablePan=false
    controls.minDistance=.85
    controls.maxDistance=5
    controls.saveState()
    const geo=new T.BufferGeometry().setFromPoints(data.vertices.map(world))
    geo.setIndex(data.faces)
    const temps=new T.BufferAttribute(new Float32Array(data.vertices.length),1)
    geo.setAttribute('temperature',temps)
    const solid=new T.ShaderMaterial({
      vertexShader,fragmentShader,
      uniforms:{ramp:{value:rgb.map(v=>new T.Vector3(...v).divideScalar(255))}},
      side:T.DoubleSide,polygonOffset:true,polygonOffsetFactor:1,polygonOffsetUnits:1
    })
    const grid=new T.MeshBasicMaterial({wireframe:true,transparent:true,opacity:.145,color:0x06142a})
    const overlay=new T.Mesh(geo,grid)
    const surface=new T.Mesh(geo,solid)
    scene.add(surface,overlay)
    let peak=0,sensor=0,selected=null
    const visibilityRay=new T.Raycaster()
    function position(el,point){
      const p=world(point).project(cam)
      el.style.left=(p.x+1)*50+'%'
      el.style.top=(1-p.y)*50+'%'
      return p
    }
    function render(){
      cam.updateMatrixWorld()
      if(renderer)renderer.render(scene,cam)
      else fallback(ctx,cam,temps,overlay.visible)
      position(label.current,data.vertices[peak])
      position(marker.current,data.locations[sensor])
      // Keep the selection in model coordinates, not in screen coordinates.
      // Hide its marker if the point is behind the surface or outside the view.
      const pin=inspection.current
      pin.hidden=true
      if(selected){
        const p=position(pin,selected)
        if(Math.abs(p.x)<=1&&Math.abs(p.y)<=1&&Math.abs(p.z)<=1){
          visibilityRay.setFromCamera(new T.Vector2(p.x,p.y),cam)
          const nearest=visibilityRay.intersectObject(surface,false)[0]
          const distance=visibilityRay.ray.origin.distanceTo(world(selected))
          pin.hidden=!!nearest&&nearest.distance<distance-.001
        }
      }
    }
    controls.addEventListener('change',render)
    let pending=null
    function pointerDown(e){
      if(!e.isPrimary||e.button!==0){pending=null;return}
      pending={id:e.pointerId,x:e.clientX,y:e.clientY}
    }
    function pointerMove(e){
      if(pending?.id===e.pointerId&&Math.hypot(e.clientX-pending.x,e.clientY-pending.y)>8)pending=null
    }
    function pointerUp(e){
      pointerMove(e)
      if(pending?.id!==e.pointerId)return
      pending=null
      const rect=canvas.getBoundingClientRect()
      const x=(e.clientX-rect.left)/rect.width*2-1
      const y=1-(e.clientY-rect.top)/rect.height*2
      const hit=pickSurface(surface,cam,[x,y])
      if(hit)onSelect(hit)
    }
    function pointerCancel(){pending=null}
    canvas.addEventListener('pointerdown',pointerDown)
    canvas.addEventListener('pointermove',pointerMove)
    canvas.addEventListener('pointerup',pointerUp)
    canvas.addEventListener('pointercancel',pointerCancel)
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
      update(field,i,s,visible,point){
        peak=i;sensor=s;overlay.visible=visible;selected=point
        field.forEach((v,k)=>temps.setX(k,v/10))
        temps.needsUpdate=true
        render()
      }
    }
    resize()
    return ()=>{
      observer.disconnect()
      canvas.removeEventListener('pointerdown',pointerDown)
      canvas.removeEventListener('pointermove',pointerMove)
      canvas.removeEventListener('pointerup',pointerUp)
      canvas.removeEventListener('pointercancel',pointerCancel)
      controls.dispose();geo.dispose();solid.dispose();grid.dispose();renderer?.dispose();canvas.remove()
    }
  },[onSelect])
  useEffect(()=>{api.current.update(values,index,probe,wire,selectedPoint)},[values,index,probe,wire,selectedPoint])
  return <div className="stage">
    <div className="mount" ref={mount} aria-label="3D blade, drag to rotate or click to inspect"/>
    <div className="pin hot" ref={label}><span>Peak {(high/10).toFixed(1)} °C</span></div>
    <div className="pin probe" ref={marker}><span>S0{probe+1}</span></div>
    <div className="inspection-pin" ref={inspection} hidden aria-hidden="true"/>
    <div className="topline"><span className="eyebrow"><Move3d size={17}/> {approx?'FACE AVERAGES · °C':'SURFACE TEMPERATURE'}</span>
    <button className={wire?'active':''} aria-pressed={wire} onClick={()=>setWire(!wire)}><Grid3X3 size={15}/>Mesh</button></div>
    <div className="tools">
      <button title="Zoom in" onClick={()=>api.current.zoom(.85)}><Plus/></button>
      <button title="Zoom out" onClick={()=>api.current.zoom(1.18)}><Minus/></button>
      <button title="Reset view" onClick={()=>api.current.reset()}><RotateCcw/></button>
    </div>
    <div className="legend"><div style={{background:'linear-gradient(90deg,'+palette.join(',')+')'}}/>
    <section>{ticks.map(v=><span key={v}>{v}</span>)}<b>°C</b></section></div>
    <div className="hint">Click to inspect · Drag to rotate</div>
  </div>
}
