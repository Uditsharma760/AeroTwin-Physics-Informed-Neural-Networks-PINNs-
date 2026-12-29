import test from 'node:test'
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {colorAt, low, high, constrained, rgb, ticks} from './src/thermal.js'

const load = path => JSON.parse(readFileSync(new URL(path, import.meta.url), 'utf8'))
const fit = load('../results/week3.json')
const mesh = load('./src/data.json')

test('legend bounds, stops and midpoint use the same sRGB scale', () => {
  assert.deepEqual(ticks,[380,505,630,755,880])
  assert.deepEqual(colorAt(low-1),rgb[0])
  assert.deepEqual(colorAt(high+1),rgb.at(-1))
  rgb.forEach((stop,i) => assert.deepEqual(colorAt(low+(high-low)*i/(rgb.length-1)),stop))
  assert.deepEqual(colorAt(630),[98,233,146])
  assert.throws(() => colorAt(NaN),RangeError)
})

test('the diffusing peak uses seconds and dimensional temperature', () => {
  const {center,affine,amplitude,log_width} = fit.weights
  const base = affine[0]+center.reduce((sum,v,i) => sum+v*affine[i+1],0)
  for(const t of [0,0.5,1]){
    const factor = (1+4*fit.alpha*t/Math.exp(log_width))**(-1.5)
    const expected = fit.base+fit.scale*(base+amplitude*factor)
    assert.ok(Math.abs(constrained(center,t*fit.seconds,fit)-expected)<1e-9)
  }
})

test('all surface samples fit the legend without clipping in either model', () => {
  assert.equal(mesh.times.length,41)
  assert.equal(mesh.vertices.length,5472)
  mesh.times.forEach((seconds,i) => {
    mesh.vertices.forEach((vertex,j) => {
      for(const c of [constrained(vertex,seconds,fit),mesh.values[i][j]/10]){
        assert.ok(c>=low && c<=high)
        assert.ok(colorAt(c).every(channel => channel>=0 && channel<=255))
      }
    })
  })
})
