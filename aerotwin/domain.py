"""All spatial coordinates use the same reference length. z is blade span."""
import numpy as np

ALPHA = 0.018
BASE, SCALE, SECONDS = 400., 500., 20.


def blade(s, side, z):
    """Map chord fraction, signed thickness fraction and span to Cartesian points."""
    s, side, z = np.broadcast_arrays(s, side, z)
    chord = .73 - .19*z
    # Closed trailing edge, NACA-style thickness and parabolic camber.
    h = 1.05*(.2969*np.sqrt(s)-.126*s-.3516*s**2+.2843*s**3-.1036*s**4)
    x, y = chord*(s-.5), chord*(.36*s*(1-s)+side*h)
    angle = .79*z-.44
    c, d = np.cos(angle), np.sin(angle)
    return np.stack((x*c-y*d+.07*z**2, x*d+y*c, z), axis=-1)


def sample(rng, n, mode="interior"):
    s, side, z, t = rng.random((4,n))
    side = side*2-1
    if mode == "boundary":
        side = np.sign(side)
        k = n//10
        z[:2*k] = np.repeat([0.,1.],k)
        side[:2*k] = rng.uniform(-1,1,2*k)
    elif mode == "initial":
        t[:] = 0
    elif mode != "interior":
        raise ValueError(mode)
    return np.column_stack((blade(s,side,z),t))


def exact(q, alpha=ALPHA):
    """3D heat kernel with a harmonic background. Returns dimensionless temperature."""
    x,y,z,t = q.T
    r2 = (x+.125)**2 + (y-.03)**2 + (z-.785)**2
    width = .065 + 4*alpha*t
    return (.04+.43*z-.135*x+.54*(.065/width)**1.5*np.exp(-r2/width))[:,None]


def mesh(n=48, levels=56):
    ang = np.arange(2*n)*np.pi/n
    s = .5-.5*np.cos(ang)
    a = blade(s, np.where(ang<np.pi,1.,-1.),np.linspace(0,1,levels+1)[:,None])
    tri = []
    for j in range(levels):
        for i in range(2*n):
            p, r = j*2*n+i, j*2*n+(i+1)%(2*n)
            tri.extend([[p,p+2*n,r],[r,p+2*n,r+2*n]])
    for offset in (0, levels*2*n):
        for i in range(n):
            lo,hi = i, i+1
            left,right = (-lo)%(2*n),(-hi)%(2*n)
            for face in [[lo,hi,left],[hi,right,left]]:
                if len(set(face))==3:
                    tri.append([offset+k for k in (face[::-1] if offset else face)])
    return a.reshape(-1,3),np.array(tri)


def sensors(rng, noise_C=1.5):
    """Synthetic observations with independent Gaussian noise in degrees Celsius."""
    if not np.isfinite(noise_C) or noise_C < 0:
        raise ValueError("noise_C must be finite and non-negative")
    xyz = blade([.03,.27,.62,.9,.15,.42,.8,.34],[1,-1,1,-1,-1,1,-1,1],
                [.12,.32,.42,.57,.72,.81,.93,.97])
    q = np.column_stack((np.repeat(xyz,9,axis=0),np.tile(np.linspace(0,1,9),8)))
    return q, exact(q)+rng.normal(0,noise_C/SCALE,(len(q),1))
