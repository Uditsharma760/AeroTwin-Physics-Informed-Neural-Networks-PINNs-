// Use one sRGB scale for the WebGL shader, fallback and legend.
export const palette=['#4431cd','#176bff','#00bdff','#0ce3ca','#b8ee5a','#ffb61f','#ff5924','#d71640']
export const low=380, high=880
export const ticks=Array.from({length:5},(_,i)=>low+(high-low)*i/4)
export const rgb=palette.map(hex=>[1,3,5].map(i=>parseInt(hex.slice(i,i+2),16)))
export function colorAt(temp){
  if(!Number.isFinite(temp))throw new RangeError('Invalid temperature')
  const f=Math.min(1,Math.max(0,(temp-low)/(high-low)))*(rgb.length-1)
  const i=Math.min(rgb.length-2,Math.floor(f))
  return rgb[i].map((v,k)=>Math.round(v+(rgb[i+1][k]-v)*(f-i)))
}

// Interpolate the scalar first. This fragment shader targets an sRGB canvas directly.
export const vertexShader = `
  attribute float temperature;
  varying float degrees;
  void main(){
    degrees = temperature;
    gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
  }`
export const fragmentShader = `
  uniform vec3 ramp[${rgb.length}];
  varying float degrees;
  void main(){
    float f = clamp((degrees - ${low}.0) / ${high-low}.0, 0.0, 1.0) * ${rgb.length-1}.0;
    int i = min(int(f), ${rgb.length-2});
    gl_FragColor = vec4(mix(ramp[i], ramp[i+1], f-float(i)), 1.0);
  }`

export function constrained([x,y,z],seconds,fit){
  const {center,affine,amplitude,log_width}=fit.weights
  const w0=Math.exp(log_width), w=w0+4*fit.alpha*seconds/fit.seconds
  const r2=(x-center[0])**2+(y-center[1])**2+(z-center[2])**2
  const theta=affine[0]+x*affine[1]+y*affine[2]+z*affine[3]+amplitude*(w0/w)**1.5*Math.exp(-r2/w)
  return fit.base+fit.scale*theta
}
