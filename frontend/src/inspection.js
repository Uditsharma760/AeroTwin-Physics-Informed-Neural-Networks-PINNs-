// Picking uses the same indexed mesh as the renderer, in its display transform.
import {Vector3, Vector2, Raycaster} from 'three'

export const world=([x,y,z])=>new Vector3(x-.03,z-.5,.04-y)

export function pickSurface(mesh,camera,ndc){
  camera.updateMatrixWorld()
  mesh.updateMatrixWorld()
  const ray=new Raycaster()
  ray.setFromCamera(new Vector2(...ndc),camera)
  const hit=ray.intersectObject(mesh,false)[0]
  if(!hit)return null
  const {a,b,c}=hit.face
  // Use the ray intersection's barycentric weights. Both surfaces and end caps
  // can be picked because the material uses DoubleSide.
  return {indices:[a,b,c],weights:hit.barycoord.toArray()}
}

export function vertexSelection(index){
  return {indices:[index],weights:[1]}
}

export function sampleSurface(mesh,selection,values){
  const {indices,weights}=selection
  const point=[0,0,0]
  let temperature=0
  indices.forEach((index,k)=>{
    const weight=weights[k]
    mesh.vertices[index].forEach((coordinate,j)=>point[j]+=weight*coordinate)
    temperature+=weight*values[index]/10 // exported values are tenths of °C
  })
  return {point,temperature}
}
