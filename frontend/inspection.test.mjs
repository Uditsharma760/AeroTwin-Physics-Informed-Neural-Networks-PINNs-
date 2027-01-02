import test from 'node:test'
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import * as T from 'three'
import {pickSurface,sampleSurface,vertexSelection,world} from './src/inspection.js'
import {constrained} from './src/thermal.js'

const read=path=>JSON.parse(readFileSync(new URL(path,import.meta.url),'utf8'))
const blade=read('./src/data.json'),fit=read('../results/week3.json')
const near=(actual,expected,tol=1e-7)=>assert.ok(Math.abs(actual-expected)<=tol,`${actual} != ${expected}`)
const matching=(actual,expected,tol)=>actual.forEach((v,i)=>near(v,expected[i],tol))

test('the display transform keeps normalized model coordinates distinct from world coordinates',()=>{
  matching(world([.12,-.08,.75]).toArray(),[.09,.25,.12])
})

test('ray picks the nearest double-sided triangle and returns its barycentric coordinates',()=>{
  const geometry=new T.BufferGeometry()
  geometry.setAttribute('position',new T.Float32BufferAttribute([
    0,0,0, 1,0,0, 0,1,0,
    0,0,-1, 1,0,-1, 0,1,-1
  ],3))
  // Deliberately reverse front winding to exercise DoubleSide.
  geometry.setIndex([0,2,1,3,4,5])
  const mesh=new T.Mesh(geometry,new T.MeshBasicMaterial({side:T.DoubleSide}))
  const cam=new T.PerspectiveCamera(40,1,.01,10)
  cam.position.set(.25,.5,3)
  cam.lookAt(.25,.5,0)
  const selection=pickSurface(mesh,cam,[0,0])
  assert.deepEqual(selection.indices,[0,2,1])
  matching(selection.weights,[.25,.5,.25])
  const fixture={vertices:[[0,0,0],[1,0,0],[0,1,0],[0,0,-1],[1,0,-1],[0,1,-1]]}
  const sampled=sampleSurface(fixture,selection,[4000,6000,8000,1000,1000,1000])
  matching(sampled.point,[.25,.5,0])
  near(sampled.temperature,650)
  assert.equal(pickSurface(mesh,cam,[-1,-1]),null)
})

test('selection of the hottest vertex exactly matches current field value',()=>{
  const values=blade.values[0],index=values.indexOf(Math.max(...values))
  const sample=sampleSurface(blade,vertexSelection(index),values)
  assert.deepEqual(sample.point,blade.vertices[index])
  near(sample.temperature,values[index]/10)
})

// Independent Python calculation on three stored triangle fixtures, including
// a cap at z=1. All temperatures use the same tenths-of-a-degree mesh samples.
test('real blade fixtures reproduce normalized coordinates and both models',()=>{
  const fixtures=[
    {face:300,step:0,weights:[.2,.3,.5],point:[.3026728,-.1322934,.0232141],soft:404.58,hard:404.59},
    {face:7050,step:18,weights:[.1,.6,.3],point:[.0826802,.0076414,.6535712],soft:637.15,hard:633.51},
    {face:10900,step:40,weights:[.25,.25,.5],point:[.1161555,.064808,1],soft:661.275,hard:667.45}
  ]
  for(const {face,step,weights,point,soft,hard} of fixtures){
    const indices=blade.faces.slice(face*3,face*3+3)
    const selection={indices,weights}
    const replay=sampleSurface(blade,selection,blade.values[step])
    const values=blade.vertices.map(p=>Math.round(10*constrained(p,blade.times[step],fit)))
    const thermal=sampleSurface(blade,selection,values)
    matching(replay.point,point)
    matching(thermal.point,point)
    near(replay.temperature,soft)
    near(thermal.temperature,hard)
  }
})
