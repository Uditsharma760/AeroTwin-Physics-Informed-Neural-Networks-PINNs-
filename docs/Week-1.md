# Week 1 review draft

## Mathematical modelling and 3D scaffolding

The project models heat conduction through a tapered, twisted blade. Three Cartesian coordinates and time enter the network. A dimensionless temperature comes out. A Gaussian hot region on a linear background gives a known solution for checking the network. Time runs from 0 to 20 seconds. Eight virtual sensors sample the surface at 2.5-second intervals.

The React viewer uses a closed Three.js mesh with 5,472 vertices and 10,940 triangular faces. It supports rotation, zoom and a mesh overlay. The geometry uses an idealized airfoil profile. No CAD file or measured temperature series was available.

For review, open the demo at zero seconds, compare the peak with sensor S06, then rotate the blade and reset the view. The mesh test verifies that each edge belongs to exactly two triangles.
