// Aero 2D, 3D mode: D3Q19 lattice Boltzmann on WebGPU compute shaders.
// Same physics as the 2D solver: regularized BGK + Smagorinsky LES, pull streaming, bounce-back walls with
// gauge-pressure momentum exchange, free-stream equilibrium inlet and side walls, zero-gradient outlet.
// Cell index c = x + nx * (y + ny * z): x = flow direction, y = up, z = depth. Populations stored f[i * n + c].
'use strict';
window.Sim3D = (() => {
  const WG = 256;
  const COMMON = /* wgsl */`
struct P { nx: u32, ny: u32, nz: u32, n: u32, U: f32, tau0: f32, K: f32, view: f32, axis: u32, k: u32, pw: u32, ph: u32, mx: f32, my: f32, nw: f32, nup: f32 };   // mx, my: moment point; nw: wheels; nup: real viscosity (0 = wall model off)
@group(0) @binding(0) var<uniform> p: P;
const E = array<vec3<i32>, 19>(vec3(0,0,0), vec3(1,0,0), vec3(-1,0,0), vec3(0,1,0), vec3(0,-1,0), vec3(0,0,1), vec3(0,0,-1),
  vec3(1,1,0), vec3(-1,-1,0), vec3(1,-1,0), vec3(-1,1,0), vec3(1,0,1), vec3(-1,0,-1), vec3(1,0,-1), vec3(-1,0,1),
  vec3(0,1,1), vec3(0,-1,-1), vec3(0,1,-1), vec3(0,-1,1));
const W = array<f32, 19>(1./3., 1./18., 1./18., 1./18., 1./18., 1./18., 1./18., 1./36., 1./36., 1./36., 1./36., 1./36., 1./36., 1./36., 1./36., 1./36., 1./36., 1./36., 1./36.);
const OPP = array<u32, 19>(0u, 2u, 1u, 4u, 3u, 6u, 5u, 8u, 7u, 10u, 9u, 12u, 11u, 14u, 13u, 16u, 15u, 18u, 17u);
fn feq(i: u32, r: f32, u: vec3<f32>) -> f32 { let eu = dot(vec3<f32>(E[i]), u); return W[i] * r * (1. + 3. * eu + 4.5 * eu * eu - 1.5 * dot(u, u)); }
fn cell(x: u32, y: u32, z: u32) -> u32 { return x + p.nx * (y + p.ny * z); }
`;
  // one solver step for every cell; also sums this workgroup's force on the part into part[wg]
  const STEP = COMMON + /* wgsl */`
@group(0) @binding(1) var<storage, read> fin: array<f32>;
@group(0) @binding(2) var<storage, read_write> fout: array<f32>;
@group(0) @binding(3) var<storage, read> mask: array<u32>;
@group(0) @binding(4) var<storage, read_write> part: array<vec4<f32>>;
@group(0) @binding(12) var<storage, read> qidx: array<i32>;   // per cell: row in qbuf, or -1 (not next to the part)
@group(0) @binding(13) var<storage, read> qbuf: array<f32>;   // per row, 19 wall distances q (0-1 of the link) from the STL
@group(0) @binding(14) var<storage, read_write> omw: array<vec4<f32>>;   // per row: last step's om and slip us (wall model)
@group(0) @binding(18) var<uniform> wh: array<vec4<f32>, 16>;   // wheel k: [2k] = axle x, y, radius, spin; [2k+1] = z from, to
var<workgroup> red: array<vec4<f32>, ${WG}>;
// spinning wheels: speed of the wall at a solid cell inside a wheel (axle along z), so the tyre surface rolls on the road
fn uw(c: vec3<f32>) -> vec3<f32> {
  for (var k = 0u; k < u32(p.nw); k++) {
    let a = wh[2u * k]; let b = wh[2u * k + 1u]; let d = c.xy - a.xy;
    if (c.z >= b.x && c.z <= b.y && dot(d, d) < (a.z + 1.) * (a.z + 1.)) { return vec3<f32>(-d.y, d.x, 0.) * a.w; }
  }
  return vec3<f32>(0.);
}
@compute @workgroup_size(${WG})
fn main(@builtin(global_invocation_id) g: vec3<u32>, @builtin(local_invocation_index) li: u32, @builtin(workgroup_id) wg: vec3<u32>,
        @builtin(num_workgroups) nw: vec3<u32>) {
  let c = g.x + g.y * nw.x * ${WG}u;
  var F = vec3<f32>(0.); var M = 0.;
  if (c < p.n) {
    if (mask[c] == 1u) {
      for (var i = 0u; i < 19u; i++) { fout[i * p.n + c] = 0.; }
    } else {
      let x = i32(c % p.nx); let y = i32((c / p.nx) % p.ny); let z = i32(c / (p.nx * p.ny));
      var f: array<f32, 19>;
      // wall model (as 2D): a wall cell gets the law-of-the-wall shear (Reichardt) at the real Reynolds number by letting
      // the air slip along the wall just enough: shear = nu_eff * (u - us) / y, nu_eff from last step's om incl. LES
      var us = vec3<f32>(0.); let r0 = qidx[c];
      if (p.nup > 0. && r0 >= 0) {
        var nrm = vec3<f32>(0.); var mov = false; var yw = 2.;
        for (var i = 1u; i < 19u; i++) {
          let q = vec3<i32>(x, y, z) - E[i];
          if (all(q >= vec3<i32>(0)) && all(q < vec3<i32>(i32(p.nx), i32(p.ny), i32(p.nz))) && mask[cell(u32(q.x), u32(q.y), u32(q.z))] == 1u) {
            nrm += vec3<f32>(E[i]); if (p.nw > .5 && any(uw(vec3<f32>(q) + .5) != vec3<f32>(0.))) { mov = true; }
          }
        }
        if (dot(nrm, nrm) > 0. && !mov) {   // not next to a spinning wheel: its wall moves
          nrm = normalize(nrm);
          for (var i = 1u; i < 19u; i++) {
            let q = vec3<i32>(x, y, z) - E[i];
            if (all(q >= vec3<i32>(0)) && all(q < vec3<i32>(i32(p.nx), i32(p.ny), i32(p.nz))) && mask[cell(u32(q.x), u32(q.y), u32(q.z))] == 1u) {
              let d = clamp(qbuf[u32(r0) * 19u + i], .01, 1.) * dot(vec3<f32>(E[i]), nrm); if (d > .05) { yw = min(yw, d); }
            }
          }
          var r1 = 0.; var m1 = vec3<f32>(0.);
          for (var i = 0u; i < 19u; i++) { let g = fin[i * p.n + c]; r1 += g; m1 += vec3<f32>(E[i]) * g; }
          let u1 = m1 / r1; let ut = u1 - dot(u1, nrm) * nrm; let a = length(ut); let om1 = omw[u32(r0)].x;
          let nue = select((p.tau0 - .5) / 3., (1. / om1 - .5) / 3., om1 > 0.);
          if (a > 1e-6) {
            var ta = sqrt(p.nup * a / yw);   // friction velocity: 8 damped steps of u/u_tau = f(y u_tau / nu) settle to 0.3%
            for (var k = 0; k < 8; k++) { let yp = yw * ta / p.nup; ta = sqrt(ta * a / max(2.5 * log(1. + .4 * yp) + 7.8 * (1. - exp(-yp / 11.) - yp / 11. * exp(-.33 * yp)), 1e-3)); }
            us = ut * clamp(1. - ta * ta * yw / (nue * a), 0., 1.);
          }
          us = mix(omw[u32(r0)].yzw, us, .02);   // eased in over ~50 steps: set from this step's speed it pumped air along the wall
        }
      }
      for (var i = 0u; i < 19u; i++) {
        let q = vec3<i32>(x, y, z) - E[i];
        if (q.x < 0 || q.y < 0 || q.y >= i32(p.ny) || q.z < 0 || q.z >= i32(p.nz)) {
          f[i] = feq(i, 1., vec3<f32>(p.U, 0., 0.));                                   // inlet + side walls: free stream
        } else if (q.x >= i32(p.nx)) {
          f[i] = fin[i * p.n + cell(p.nx - 1u, u32(q.y), u32(q.z))];                     // zero-gradient outlet
        } else {
          let qc = cell(u32(q.x), u32(q.y), u32(q.z));
          if (mask[qc] == 1u) {
            // curved wall (Bouzidi interpolated bounce-back): the surface sits q of the way to the solid cell, not halfway,
            // so the part has its real shape instead of grid steps. Falls back to plain bounce-back without a q.
            let v = fin[OPP[i] * p.n + c]; var fb = v; let r = qidx[c];
            var mv = 6. * W[i] * dot(vec3<f32>(E[i]), us);   // moving wall (wall-model slip, spinning wheel): + 6 w (e . u_wall)
            if (p.nw > .5) { mv += 6. * W[i] * dot(vec3<f32>(E[i]), uw(vec3<f32>(q) + .5)); }
            fb = v + mv;
            if (r >= 0) {
              let qq = clamp(qbuf[u32(r) * 19u + i], .01, 1.);
              if (qq < .5) {
                let p2 = vec3<i32>(x, y, z) + E[i];
                if (all(p2 >= vec3<i32>(0)) && all(p2 < vec3<i32>(i32(p.nx), i32(p.ny), i32(p.nz))) && mask[cell(u32(p2.x), u32(p2.y), u32(p2.z))] != 1u) {
                  fb = 2. * qq * v + (1. - 2. * qq) * fin[OPP[i] * p.n + cell(u32(p2.x), u32(p2.y), u32(p2.z))] + mv;
                }
              } else { fb = v / (2. * qq) + (1. - 1. / (2. * qq)) * fin[i * p.n + c] + mv / (2. * qq); }
            }
            f[i] = fb; F -= vec3<f32>(E[i]) * ((v - W[i]) + (fb - W[i]));                 // momentum exchange, gauge pressure
          } else { f[i] = fin[i * p.n + qc]; }
        }
      }
      M = (f32(x) + .5 - p.mx) * F.y - (f32(y) + .5 - p.my) * F.x;   // pitching moment about z (cell centre as the lever)
      var r = 0.; var m = vec3<f32>(0.);
      for (var i = 0u; i < 19u; i++) { r += f[i]; m += vec3<f32>(E[i]) * f[i]; }
      let u = m / r;
      var xx = 0.; var yy = 0.; var zz = 0.; var xy = 0.; var xz = 0.; var yz = 0.;
      var fe: array<f32, 19>;
      for (var i = 0u; i < 19u; i++) {
        fe[i] = feq(i, r, u); let d = f[i] - fe[i]; let e = vec3<f32>(E[i]);
        xx += e.x * e.x * d; yy += e.y * e.y * d; zz += e.z * e.z * d; xy += e.x * e.y * d; xz += e.x * e.z * d; yz += e.y * e.z * d;
      }
      let S = sqrt(xx * xx + yy * yy + zz * zz + 2. * (xy * xy + xz * xz + yz * yz));
      let om = 2. / (p.tau0 + sqrt(p.tau0 * p.tau0 + p.K * S / r));                      // Smagorinsky
      if (r0 >= 0) { omw[u32(r0)] = vec4<f32>(om, us); }
      for (var i = 0u; i < 19u; i++) {                                                   // regularized collision
        let e = vec3<f32>(E[i]);
        let q = (e.x * e.x - 1./3.) * xx + (e.y * e.y - 1./3.) * yy + (e.z * e.z - 1./3.) * zz + 2. * (e.x * e.y * xy + e.x * e.z * xz + e.y * e.z * yz);
        fout[i * p.n + c] = fe[i] + (1. - om) * W[i] * 4.5 * q;
      }
    }
  }
  red[li] = vec4<f32>(F, M); workgroupBarrier();
  for (var s = ${WG / 2}u; s > 0u; s = s >> 1u) { if (li < s) { red[li] += red[li + s]; } workgroupBarrier(); }
  if (li == 0u) { part[wg.x + wg.y * nw.x] = red[0]; }
}`;
  // start state: free stream (plus 1% cross-wind to break symmetry); sealed holes (mask 2) start at rest
  const INIT = COMMON + /* wgsl */`
@group(0) @binding(2) var<storage, read_write> fout: array<f32>;
@group(0) @binding(3) var<storage, read> mask: array<u32>;
@compute @workgroup_size(${WG})
fn main(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
  let c = g.x + g.y * nw.x * ${WG}u; if (c >= p.n) { return; }
  let u = select(vec3<f32>(0.), vec3<f32>(p.U, .01 * p.U, 0.), mask[c] == 0u);
  for (var i = 0u; i < 19u; i++) { fout[i * p.n + c] = feq(i, 1., u); }
}`;
  // ---- shared helpers for the passes below: smoke (dye) and the 3D view ----
  // D: smoke rake. Filaments at nl heights from y0 over h, and nzl depths from z0 over zw (1 = the centre plane).
  const RAKE = /* wgsl */`
struct D { y0: f32, h: f32, nl: f32, z0: f32, zw: f32, nzl: f32, dt: f32, smoke: f32 };
fn rakeY(i: u32) -> f32 { return D_.y0 + (f32(i) + .5) * D_.h / D_.nl; }
fn rakeZ(j: u32) -> f32 { if (D_.nzl < 1.5) { return D_.z0 + D_.zw * .5; } return D_.z0 + (f32(j) + .5) * D_.zw / D_.nzl; }
fn inb(i: vec3<i32>) -> bool { return all(i >= vec3<i32>(0)) && all(i < vec3<i32>(i32(p.nx), i32(p.ny), i32(p.nz))); }
fn cid(i: vec3<i32>) -> u32 { return cell(u32(i.x), u32(i.y), u32(i.z)); }
`;
  const TRI = (name, read) => /* wgsl */`
fn ${name}(q: vec3<f32>) -> vec4<f32> {   // trilinear sample at a point (cell centres at i + .5)
  let g = q - .5; let b = vec3<i32>(floor(g)); let t = g - floor(g); var s = vec4<f32>(0.);
  for (var k = 0u; k < 8u; k++) {
    let o = vec3<i32>(i32(k & 1u), i32((k >> 1u) & 1u), i32((k >> 2u) & 1u)); let i = clamp(b + o, vec3<i32>(0), vec3<i32>(i32(p.nx) - 1, i32(p.ny) - 1, i32(p.nz) - 1));
    let w = select(1. - t.x, t.x, o.x == 1) * select(1. - t.y, t.y, o.y == 1) * select(1. - t.z, t.z, o.z == 1);
    s += w * ${read};
  }
  return s;
}`;
  // velocity field (density, u) for smoke, streamlines and the 3D view; solid cells read as still air
  const MACRO = COMMON + /* wgsl */`
@group(0) @binding(1) var<storage, read> fin: array<f32>;
@group(0) @binding(3) var<storage, read> mask: array<u32>;
@group(0) @binding(7) var<storage, read_write> vel: array<vec4<f32>>;
@compute @workgroup_size(${WG})
fn main(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
  let c = g.x + g.y * nw.x * ${WG}u; if (c >= p.n) { return; }
  if (mask[c] == 1u) { vel[c] = vec4<f32>(1., 0., 0., 0.); return; }
  var r = 0.; var m = vec3<f32>(0.);
  for (var i = 0u; i < 19u; i++) { let v = fin[i * p.n + c]; r += v; m += vec3<f32>(E[i]) * v; }
  vel[c] = vec4<f32>(r, m / r);
}`;
  // smoke: carried with the flow, MacCormack scheme (forward step, a backward check, half the error added back, clamped to
  // the neighbours it came from). Plain semi-Lagrangian (as in 2D) blurred thin filaments within a part length.
  // Pass 1 (DYE1) writes the plain forward step to tmp; pass 2 (DYE2) corrects it. The inlet rake feeds both.
  const DYEHEAD = COMMON + /* wgsl */`
@group(0) @binding(3) var<storage, read> mask: array<u32>;
@group(0) @binding(7) var<storage, read> vel: array<vec4<f32>>;
@group(0) @binding(8) var<storage, read> din: array<f32>;
@group(0) @binding(10) var<uniform> D_: D;
` + RAKE + TRI('dyeAt', 'vec4<f32>(din[cid(i)])') + /* wgsl */`
fn rakeAt(y: u32, z: u32) -> f32 {
  let sy = (f32(y) + .5 - D_.y0) / D_.h * D_.nl; var dy = 1e9;
  if (sy >= 0. && sy <= D_.nl) { dy = abs(fract(sy) - .5) * D_.h / D_.nl; }
  var dz = abs(f32(z) + .5 - rakeZ(0u));
  if (D_.nzl > 1.5) { let sz = (f32(z) + .5 - D_.z0) / D_.zw * D_.nzl; dz = 1e9; if (sz >= 0. && sz <= D_.nzl) { dz = abs(fract(sz) - .5) * D_.zw / D_.nzl; } }
  return 1. - smoothstep(.8, 2., length(vec2<f32>(dy, dz)));
}
`;
  const DYE1 = DYEHEAD + /* wgsl */`
@group(0) @binding(14) var<storage, read_write> tmp: array<f32>;
@compute @workgroup_size(${WG})
fn main(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
  let c = g.x + g.y * nw.x * ${WG}u; if (c >= p.n) { return; }
  let x = c % p.nx; let y = (c / p.nx) % p.ny; let z = c / (p.nx * p.ny);
  if (x < 2u) { tmp[c] = rakeAt(y, z); return; }
  if (mask[c] == 1u) { tmp[c] = 0.; return; }
  tmp[c] = dyeAt(vec3<f32>(f32(x), f32(y), f32(z)) + .5 - vel[c].yzw * D_.dt).x;
}`;
  const DYE2 = DYEHEAD + TRI('tmpAt', 'vec4<f32>(tmp[cid(i)])') + /* wgsl */`
@group(0) @binding(14) var<storage, read> tmp: array<f32>;
@group(0) @binding(9) var<storage, read_write> dout: array<f32>;
@compute @workgroup_size(${WG})
fn main(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
  let c = g.x + g.y * nw.x * ${WG}u; if (c >= p.n) { return; }
  let x = c % p.nx; let y = (c / p.nx) % p.ny; let z = c / (p.nx * p.ny);
  if (x < 2u) { dout[c] = rakeAt(y, z); return; }
  if (mask[c] == 1u) { dout[c] = 0.; return; }
  let q = vec3<f32>(f32(x), f32(y), f32(z)) + .5; let u = vel[c].yzw * D_.dt;
  let back = tmpAt(q + u).x;                                       // carry the forward result back again
  var v = tmp[c] + .5 * (din[c] - back);                           // add back half the round-trip error
  let s = q - u - .5; let b = vec3<i32>(floor(s)); var lo = 1e9; var hi = -1e9;   // clamp: no new highs or lows
  for (var k = 0u; k < 8u; k++) {
    let i = clamp(b + vec3<i32>(i32(k & 1u), i32((k >> 1u) & 1u), i32((k >> 2u) & 1u)), vec3<i32>(0), vec3<i32>(i32(p.nx) - 1, i32(p.ny) - 1, i32(p.nz) - 1));
    let d = din[cid(i)]; lo = min(lo, d); hi = max(hi, d);
  }
  dout[c] = clamp(v, lo, hi);
}`;
  // streamlines: one thread per filament of the rake, traced through the flow (RK2, fixed arc length per point)
  const NPT = 512;
  const STREAM = COMMON + /* wgsl */`
@group(0) @binding(3) var<storage, read> mask: array<u32>;
@group(0) @binding(7) var<storage, read> vel: array<vec4<f32>>;
@group(0) @binding(10) var<uniform> D_: D;
@group(0) @binding(11) var<storage, read_write> pts: array<vec4<f32>>;
` + RAKE + TRI('velAt', 'vel[cid(i)]') + /* wgsl */`
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  let nl = u32(D_.nl); let nzl = u32(D_.nzl); let L = g.x; if (L >= nl * nzl) { return; }
  var q = vec3<f32>(2.5, rakeY(L % nl), rakeZ(L / nl)); var alive = true;
  for (var k = 0u; k < ${NPT}u; k++) {
    if (!alive) { pts[L * ${NPT}u + k] = vec4<f32>(q, -1.); continue; }
    let u = velAt(q).yzw; let s = length(u); pts[L * ${NPT}u + k] = vec4<f32>(q, s);
    if (s < 1e-5) { alive = false; continue; }
    let mid = q + .5 * u / s; let u2 = velAt(mid).yzw; q += u2 / max(length(u2), 1e-6);
    let i = vec3<i32>(floor(q));
    if (!inb(i) || mask[cid(i)] == 1u) { alive = false; }
  }
}`;
  // slice picture: axis 0 = side (x-y at z = k), 1 = top (x-z at y = k), 2 = front (z-y at x = k); smoke blended in
  const DRAW = COMMON + /* wgsl */`
@group(0) @binding(7) var<storage, read> vel: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> mask: array<u32>;
@group(0) @binding(5) var<storage, read> lut: array<vec4<f32>, 512>;
@group(0) @binding(8) var<storage, read> dye: array<f32>;
@group(0) @binding(10) var<uniform> D_: D;
` + RAKE + /* wgsl */`
struct VO { @builtin(position) pos: vec4<f32> };
@vertex fn vs(@builtin(vertex_index) i: u32) -> VO { let q = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u)); return VO(vec4<f32>(q * 2. - 1., 0., 1.)); }
fn at(a: i32, b: i32) -> vec3<i32> {   // slice pixel (a right, b up) -> cell
  if (p.axis == 0u) { return vec3<i32>(a, b, i32(p.k)); }
  if (p.axis == 1u) { return vec3<i32>(a, i32(p.k), i32(p.nz) - 1 - b); }
  return vec3<i32>(i32(p.k), b, i32(p.nz) - 1 - a);
}
fn mac(q0: vec3<i32>) -> vec4<f32> {   // density, velocity (solid: at rest), from the MACRO pass
  let q = clamp(q0, vec3<i32>(0), vec3<i32>(i32(p.nx) - 1, i32(p.ny) - 1, i32(p.nz) - 1));
  return vel[cell(u32(q.x), u32(q.y), u32(q.z))];
}
@fragment fn fs(v: VO) -> @location(0) vec4<f32> {
  let a = i32(v.pos.x); let b = i32(p.ph) - 1 - i32(v.pos.y); let q = at(a, b); let c = cell(u32(q.x), u32(q.y), u32(q.z));
  if (mask[c] == 1u) { return vec4<f32>(52., 56., 64., 255.) / 255.; }
  let m = mac(q); var t = .5; var row = 256u;
  if (p.view < .5) { t = length(m.yzw) / (1.6 * p.U); row = 0u; }
  else if (p.view < 1.5) { t = .5 + ((m.x - 1.) / 3.) / (.5 * p.U * p.U) / 4.; }           // Cp mapped to [-2, 2]
  else {                                                                                  // vorticity normal to the slice
    // w = d(u.b)/da - d(u.a)/db with a = screen right, b = screen up (central differences, as in 2D)
    let ia = at(a + 1, b) - at(a, b); let ib = at(a, b + 1) - at(a, b);
    let da = vec3<f32>(ia); let db = vec3<f32>(ib);
    let w = dot(mac(q + ia).yzw - mac(q - ia).yzw, db) - dot(mac(q + ib).yzw - mac(q - ib).yzw, da);
    t = .5 + w / (.1 * p.U);
  }
  var col = lut[row + u32(clamp(t, 0., 1.) * 255.)].rgb;
  if (D_.smoke > .5) { col = mix(col, vec3<f32>(244., 246., 250.) / 255., clamp(dye[c], 0., 1.) * .8); }
  return vec4<f32>(col, 1.);
}`;
  // 3D view, in passes: (1) the part's real STL mesh, shaded (vector: smooth at any zoom); (2) a ray per pixel draws the
  // floor grid where nothing else is; (3) smoke dots and streamlines, depth-tested.
  // Orthographic camera, so it reads like an isometric drawing.
  const CAM = /* wgsl */`
struct C { ro: vec4<f32>, r: vec4<f32>, u: vec4<f32>, f: vec4<f32>, t: vec4<f32> };   // ro.w = half height, r.w = aspect, u.w = Cp surface, f.w = depth range
fn project(q: vec3<f32>) -> vec4<f32> {   // cell coordinates -> clip space (orthographic), depth = distance along the view / range
  let d = q - cam.t.xyz;
  return vec4<f32>(dot(d, cam.r.xyz) / (cam.ro.w * cam.r.w), dot(d, cam.u.xyz) / cam.ro.w, clamp(dot(q - cam.ro.xyz, cam.f.xyz) / cam.f.w, 0., 1.), 1.);
}
`;
  // the selected view at a point of the 3D view (needs lut at 5, cam at 6, vel at 7): speed, Cp, or vorticity strength |w|,
  // orange when it spins counter-clockwise as the viewer sees it (w toward the camera), as on a slice. w.z alone flipped
  // from noise where w lies along x or y. Diverging views fade from
  // white (near 0) to the map's blue or orange end, as its middle is black and reads as nothing on smoke.
  const QTY = /* wgsl */`
fn vc(i: vec3<i32>) -> vec4<f32> { let j = clamp(i, vec3<i32>(0), vec3<i32>(i32(p.nx) - 1, i32(p.ny) - 1, i32(p.nz) - 1)); return vel[j.x + i32(p.nx) * (j.y + i32(p.ny) * j.z)]; }
fn qcol(q: vec3<f32>) -> vec3<f32> {
  let i = vec3<i32>(floor(q)); let m = vc(i); var t = .5;
  if (p.view < .5) { return lut[u32(clamp(length(m.yzw) / (1.6 * p.U), 0., 1.) * 255.)].rgb; }
  if (p.view < 1.5) { t = .5 + ((m.x - 1.) / 3.) / (.5 * p.U * p.U) / 4.; }   // Cp mapped to [-2, 2], as on a slice
  else {
    let dx = vc(i + vec3<i32>(1, 0, 0)).yzw - vc(i - vec3<i32>(1, 0, 0)).yzw; let dy = vc(i + vec3<i32>(0, 1, 0)).yzw - vc(i - vec3<i32>(0, 1, 0)).yzw;
    let dz = vc(i + vec3<i32>(0, 0, 1)).yzw - vc(i - vec3<i32>(0, 0, 1)).yzw;
    let w = vec3<f32>(dy.z - dz.y, dz.x - dx.z, dx.y - dy.x);   // 2 x curl, the same scale as the slice view's w
    t = .5 + select(-1., 1., dot(w, cam.f.xyz) < 0.) * length(w) / (.1 * p.U);
  }
  t = clamp(t, 0., 1.);
  return mix(vec3<f32>(.92, .94, .97), lut[select(256u, 511u, t > .5)].rgb, min(1., abs(t - .5) * 8.));   // the map's end colour by sign
}
`;
  const MESH = COMMON + CAM + /* wgsl */`
@group(0) @binding(5) var<storage, read> lut: array<vec4<f32>, 512>;
@group(0) @binding(6) var<uniform> cam: C;
@group(0) @binding(7) var<storage, read> vel: array<vec4<f32>>;
struct MO { @builtin(position) pos: vec4<f32>, @location(0) col: vec3<f32> };
@vertex fn vs(@location(0) q: vec3<f32>, @location(1) n0: vec3<f32>) -> MO {
  var o: MO; o.pos = project(q);
  var n = normalize(n0 + vec3<f32>(1e-6)); if (dot(n, cam.f.xyz) > 0.) { n = -n; }   // two-sided: STL normals are not always outward
  var c0 = vec3<f32>(.42, .44, .5);
  if (cam.u.w > .5) {   // surface Cp from the air just outside the surface
    let i = clamp(vec3<i32>(floor(q + n * 1.5)), vec3<i32>(0), vec3<i32>(i32(p.nx) - 1, i32(p.ny) - 1, i32(p.nz) - 1));
    let r = vel[i.x + i32(p.nx) * (i.y + i32(p.ny) * i.z)].x;
    // the pressure scale is near black at Cp 0 (good for flow slices, bad on a surface): lift it toward grey
    c0 = lut[256u + u32(clamp(.5 + ((r - 1.) / 3.) / (.5 * p.U * p.U) / 4., 0., 1.) * 255.)].rgb * .8 + vec3<f32>(.2);
  }
  let L = normalize(vec3<f32>(.35, .9, .45));
  o.col = c0 * (.3 + .7 * max(dot(n, L), 0.)) + vec3<f32>(.06) * pow(1. - abs(dot(n, cam.f.xyz)), 3.);
  return o;
}
@fragment fn fs(v: MO) -> @location(0) vec4<f32> { return vec4<f32>(v.col, 1.); }`;
  const RAY = COMMON + CAM + /* wgsl */`
@group(0) @binding(6) var<uniform> cam: C;
@group(0) @binding(15) var mdepth: texture_depth_2d;
struct VO { @builtin(position) pos: vec4<f32> };
@vertex fn vs(@builtin(vertex_index) i: u32) -> VO { let q = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u)); return VO(vec4<f32>(q * 2. - 1., 0., 1.)); }
@fragment fn fs(v: VO) -> @location(0) vec4<f32> {   // premultiplied colour, blended over the mesh
  let uv = vec2<f32>(v.pos.x / f32(p.pw) * 2. - 1., 1. - v.pos.y / f32(p.ph) * 2.);
  let ro = cam.ro.xyz + cam.r.xyz * uv.x * cam.ro.w * cam.r.w + cam.u.xyz * uv.y * cam.ro.w; let rd = cam.f.xyz;
  let md = textureLoad(mdepth, vec2<i32>(v.pos.xy), 0); let mesh = md < 1.;
  let bmax = vec3<f32>(f32(p.nx), f32(p.ny), f32(p.nz)); let inv = 1. / select(rd, vec3<f32>(1e-6), abs(rd) < vec3<f32>(1e-6));
  let ta = (vec3<f32>(0.) - ro) * inv; let tb = (bmax - ro) * inv;
  let t0 = max(max(min(ta.x, tb.x), min(ta.y, tb.y)), min(ta.z, tb.z)); var t1 = min(min(max(ta.x, tb.x), max(ta.y, tb.y)), max(ta.z, tb.z));
  let bg = mix(vec3<f32>(.047, .051, .063), vec3<f32>(.09, .1, .12), uv.y * .5 + .5);
  let box = t1 > max(t0, 0.);
  var base = bg;
  if (box && !mesh) {   // left through the floor: faint grid every 8 cells
    let q = ro + rd * t1;
    if (q.y < .5) { let gr = abs(fract(q.xz / 8. + .5) - .5) * 8.; base = mix(vec3<f32>(.11, .12, .14), vec3<f32>(.2, .22, .25), 1. - smoothstep(0., .6, min(gr.x, gr.y))); }
  }
  if (mesh) { return vec4<f32>(0.); }
  return vec4<f32>(base, 1.);
}`;
  // smoke dots: tracer particles let go at the rake and carried by the flow (RK2), every smoke step (8 solver steps).
  // pp[i] = position (cells), age in steps; age < 0 = waiting to be let go (staggered after a reset, or between puffs).
  // S = dots in use, solver step count, pulse on/off, lifetime in steps. Puffs: 1/4 of every third of a tunnel crossing.
  // ph = each dot's last TK positions (a ring, slot = smoke step), drawn as its trail: the path it really took.
  const NPMAX = 65536, TK = 8;
  const PART = COMMON + /* wgsl */`
@group(0) @binding(3) var<storage, read> mask: array<u32>;
@group(0) @binding(7) var<storage, read> vel: array<vec4<f32>>;
@group(0) @binding(10) var<uniform> D_: D;
@group(0) @binding(16) var<storage, read_write> pp: array<vec4<f32>>;
@group(0) @binding(17) var<uniform> S: vec4<f32>;
@group(0) @binding(19) var<storage, read_write> ph: array<vec4<f32>>;
` + RAKE + TRI('velAt', 'vel[cid(i)]') + /* wgsl */`
fn hash(a: u32) -> f32 { var h = a * 747796405u + 2891336453u; h = ((h >> ((h >> 28u) + 4u)) ^ h) * 277803737u; return f32((h >> 22u) ^ h) / 4294967296.; }
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  let i = g.x; if (f32(i) >= S.x) { return; }
  var q = pp[i]; let dt = D_.dt;
  if (q.w >= 0.) {
    let u1 = velAt(q.xyz).yzw; let u2 = velAt(q.xyz + .5 * dt * u1).yzw;
    q = vec4<f32>(q.xyz + dt * u2, q.w + dt);
    let c = vec3<i32>(floor(q.xyz));
    if (!inb(c) || mask[cid(c)] == 1u || q.w > S.w) { q.w = -1.; }   // left the tunnel, hit the part, or too old
    else { ph[i * ${TK}u + u32(S.y / 8.) % ${TK}u] = vec4<f32>(q.xyz, 1.); }
    pp[i] = q; return;
  }
  q.w += dt; if (q.w < 0.) { pp[i] = q; return; }
  let per = S.w / 4.5;
  if (S.z > .5 && fract(S.y / per) > .25) { pp[i] = vec4<f32>(q.xyz, -.5 * dt); return; }   // between puffs: wait
  let s = i * 4u + u32(S.y) * 2654435761u; let nl = u32(D_.nl); let k = min(u32(hash(s) * D_.nl * D_.nzl), nl * u32(D_.nzl) - 1u);
  let len = select(p.U * dt, p.U * per * .25, S.z > .5);   // spread along x over one smoke step, or over the puff
  let n = vec3<f32>(1. + hash(s + 1u) * len, rakeY(k % nl) + (hash(s + 2u) - .5) * 1.4, rakeZ(k / nl) + (hash(s + 3u) - .5) * 1.4);
  pp[i] = vec4<f32>(n, 0.);
  for (var j = 0u; j < ${TK}u; j++) { ph[i * ${TK}u + j] = vec4<f32>(n, 1.); }   // a new dot has no trail yet
}`;
  // each dot drawn as its trail: TK - 1 segments through its last positions, fading toward the oldest, in the view's colour
  const DOTS = COMMON + CAM + /* wgsl */`
@group(0) @binding(5) var<storage, read> lut: array<vec4<f32>, 512>;
@group(0) @binding(6) var<uniform> cam: C;
@group(0) @binding(7) var<storage, read> vel: array<vec4<f32>>;
@group(0) @binding(16) var<storage, read> pp: array<vec4<f32>>;
@group(0) @binding(17) var<uniform> S: vec4<f32>;
@group(0) @binding(19) var<storage, read> ph: array<vec4<f32>>;
` + QTY + /* wgsl */`
struct DO { @builtin(position) pos: vec4<f32>, @location(0) col: vec4<f32> };
@vertex fn vs(@builtin(vertex_index) vi: u32) -> DO {
  let per = 2u * (${TK}u - 1u); let L = vi / per; let j = (vi % per) / 2u + (vi & 1u);   // j: 0 = newest point
  let q = pp[L]; var o: DO; o.col = vec4<f32>(0.);
  if (q.w < 0.) { o.pos = vec4<f32>(2., 2., 2., 1.); return o; }
  o.pos = project(ph[L * ${TK}u + (u32(S.y / 8.) + ${TK}u - j) % ${TK}u].xyz);
  var c = qcol(q.xyz); if (p.view < .5) { c = c * 1.15 + .08; }
  o.col = vec4<f32>(c, 1. - f32(j) / f32(${TK}u - 1u));
  return o;
}
@fragment fn fs(v: DO) -> @location(0) vec4<f32> { return v.col; }`;
  // streamlines drawn as line segments, coloured by the selected view, hidden behind the part by the view's depth
  const LINES = COMMON + CAM + /* wgsl */`
@group(0) @binding(5) var<storage, read> lut: array<vec4<f32>, 512>;
@group(0) @binding(6) var<uniform> cam: C;
@group(0) @binding(11) var<storage, read> pts: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read> vel: array<vec4<f32>>;
` + QTY + /* wgsl */`
struct LO { @builtin(position) pos: vec4<f32>, @location(0) col: vec3<f32> };
@vertex fn vs(@builtin(vertex_index) vi: u32) -> LO {
  let per = 2u * (${NPT}u - 1u); let L = vi / per; let j = vi % per; let s = j / 2u;
  let a = pts[L * ${NPT}u + s]; let b = pts[L * ${NPT}u + s + 1u]; let q = select(a, b, (j & 1u) == 1u);
  var o: LO; o.col = vec3<f32>(0.);
  if (a.w < 0. || b.w < 0.) { o.pos = vec4<f32>(2., 2., 2., 1.); return o; }
  let d = q.xyz - cam.t.xyz;
  o.pos = vec4<f32>(dot(d, cam.r.xyz) / (cam.ro.w * cam.r.w), dot(d, cam.u.xyz) / cam.ro.w, clamp(dot(q.xyz - cam.ro.xyz, cam.f.xyz) / cam.f.w, 0., 1.), 1.);
  o.col = qcol(q.xyz); if (p.view < .5) { o.col = o.col * 1.15 + .08; }
  return o;
}
@fragment fn fs(v: LO) -> @location(0) vec4<f32> { return vec4<f32>(v.col, 1.); }`;

  let dev, fmt, pipe = {}, buf = {}, bg = {}, nwx = 0, nwy = 1, dims = [0, 0, 0], ctx, canvas, ready = null, err = '', depthTex = null;
  const uni = new ArrayBuffer(64), uf = new Float32Array(uni), uu = new Uint32Array(uni), dyeU = new Float32Array(8), camU = new Float32Array(20);
  function init(cv) {   // returns a promise of true/false; err explains why 3D is off
    canvas = cv;
    return ready ||= (async () => {
      err = ''; depthTex = null;   // after a device loss everything is rebuilt on the new device
      try {
        if (!navigator.gpu) throw new Error('this app build has no WebGPU');
        const ad = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
        if (!ad) throw new Error('no WebGPU graphics adapter');
        dev = await ad.requestDevice({ requiredLimits: { maxBufferSize: ad.limits.maxBufferSize, maxStorageBufferBindingSize: ad.limits.maxStorageBufferBindingSize } });
        dev.lost.then(i => { err = `GPU device lost (${i.message}). Switch to 2D and back to 3D to restart it.`; ready = null; });
        dev.onuncapturederror = ev => console.error('WebGPU:', ev.error.message);
        fmt = navigator.gpu.getPreferredCanvasFormat();
        ctx = canvas.getContext('webgpu'); ctx.configure({ device: dev, format: fmt, alphaMode: 'opaque' });
        const mod = code => dev.createShaderModule({ code });
        const comp = code => dev.createComputePipeline({ layout: 'auto', compute: { module: mod(code), entryPoint: 'main' } });
        pipe.step = comp(STEP); pipe.init = comp(INIT); pipe.macro = comp(MACRO); pipe.dye1 = comp(DYE1); pipe.dye2 = comp(DYE2); pipe.stream = comp(STREAM);
        const rend = (code, extra) => { const m = mod(code); return dev.createRenderPipeline({ layout: 'auto', vertex: { module: m, entryPoint: 'vs' }, fragment: { module: m, entryPoint: 'fs', targets: [{ format: fmt }] }, ...extra }); };
        pipe.draw = rend(DRAW, {});
        const mm = mod(MESH);   // the STL itself: position + normal per vertex
        pipe.mesh = dev.createRenderPipeline({ layout: 'auto', vertex: { module: mm, entryPoint: 'vs', buffers: [{ arrayStride: 24, attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x3' }, { shaderLocation: 1, offset: 12, format: 'float32x3' }] }] },
          fragment: { module: mm, entryPoint: 'fs', targets: [{ format: fmt }] }, primitive: { cullMode: 'none' }, depthStencil: { format: 'depth24plus', depthWriteEnabled: true, depthCompare: 'less' } });
        const rm = mod(RAY);    // floor, blended over the mesh (premultiplied alpha)
        pipe.ray = dev.createRenderPipeline({ layout: 'auto', vertex: { module: rm, entryPoint: 'vs' },
          fragment: { module: rm, entryPoint: 'fs', targets: [{ format: fmt, blend: { color: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha' }, alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha' } } }] } });
        pipe.part = comp(PART); const dm = mod(DOTS);   // smoke dots: alpha-blended lines, behind the part by its depth
        pipe.dots = dev.createRenderPipeline({ layout: 'auto', vertex: { module: dm, entryPoint: 'vs' }, primitive: { topology: 'line-list' },
          fragment: { module: dm, entryPoint: 'fs', targets: [{ format: fmt, blend: { color: { srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha' }, alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha' } } }] },
          depthStencil: { format: 'depth24plus', depthWriteEnabled: false, depthCompare: 'less-equal' } });
        pipe.lines = rend(LINES, { primitive: { topology: 'line-list' }, depthStencil: { format: 'depth24plus', depthWriteEnabled: false, depthCompare: 'less-equal' } });
        const U = GPUBufferUsage;
        buf.uni = dev.createBuffer({ size: 64, usage: U.UNIFORM | U.COPY_DST });
        buf.wh = dev.createBuffer({ size: 256, usage: U.UNIFORM | U.COPY_DST });
        buf.dyeU = dev.createBuffer({ size: 32, usage: U.UNIFORM | U.COPY_DST });
        buf.cam = dev.createBuffer({ size: 80, usage: U.UNIFORM | U.COPY_DST });
        buf.lut = dev.createBuffer({ size: 512 * 16, usage: U.STORAGE | U.COPY_DST });
        buf.pts = dev.createBuffer({ size: 60 * 7 * NPT * 16, usage: U.STORAGE });   // up to 60 heights x 7 depths
        buf.qbuf = dev.createBuffer({ size: 19 * 4, usage: U.STORAGE | U.COPY_DST });   // replaced by setQ
        buf.omw = dev.createBuffer({ size: 16, usage: U.STORAGE });                       // replaced by setQ
        buf.pp = dev.createBuffer({ size: NPMAX * 16, usage: U.STORAGE | U.COPY_DST });
        buf.ph = dev.createBuffer({ size: NPMAX * TK * 16, usage: U.STORAGE });
        buf.parU = dev.createBuffer({ size: 16, usage: U.UNIFORM | U.COPY_DST });
        buf.parStage = dev.createBuffer({ size: 1024 * 16, usage: U.COPY_SRC | U.COPY_DST });   // one S per smoke pass of a batch
        return true;
      } catch (e) { err = e.message; return false; }
    })();
  }
  function setLut(rgba) { dev.queue.writeBuffer(buf.lut, 0, rgba); }   // Float32Array(512 * 4): row 0 speed, row 1 diverging
  let cur = 0, dcur = 0, busy = false, dyeCount = 0, velFresh = false, gen = 0, sizeErr = '', tcount = 0, allocN = 0;   // gen: bumped by alloc/reset
  function alloc(nx, ny, nz) {
    for (const k of ['f0', 'f1', 'mask', 'partA', 'partB', 'read', 'vel', 'd0', 'd1', 'tmp', 'qidx']) buf[k]?.destroy();
    dims = [nx, ny, nz]; const n = nx * ny * nz, groups = Math.ceil(n / WG), lim = dev.limits.maxStorageBufferBindingSize; gen++; bg.ray = null;
    sizeErr = 19 * n * 4 > lim ? `This grid needs ${Math.ceil(19 * n * 4 / 2 ** 20)} MB per buffer; this GPU allows ${Math.floor(lim / 2 ** 20)} MB. Use a coarser grid.` : '';
    if (sizeErr) return;
    // a grid that fits the binding limit can still be more than the GPU has free (Ultra: ~2 GB); that only shows as an error later
    const an = ++allocN; dev.pushErrorScope('out-of-memory');   // popped at the end of alloc
    nwx = Math.min(groups, 32768); nwy = Math.ceil(groups / nwx);   // 2D dispatch: a 1D one is capped at 65535 groups
    const S = GPUBufferUsage.STORAGE, CD = GPUBufferUsage.COPY_DST;
    buf.f0 = dev.createBuffer({ size: 19 * n * 4, usage: S }); buf.f1 = dev.createBuffer({ size: 19 * n * 4, usage: S });
    buf.mask = dev.createBuffer({ size: n * 4, usage: S | CD });
    buf.vel = dev.createBuffer({ size: n * 16, usage: S });
    buf.d0 = dev.createBuffer({ size: n * 4, usage: S | CD }); buf.d1 = dev.createBuffer({ size: n * 4, usage: S | CD });
    buf.tmp = dev.createBuffer({ size: n * 4, usage: S });
    buf.qidx = dev.createBuffer({ size: n * 4, usage: S | CD }); dev.queue.writeBuffer(buf.qidx, 0, new Int32Array(n).fill(-1));
    // even and odd steps write their forces to separate buffers: air trapped in a slot bounces back and forth every step,
    // and reading one parity only turned that into a steady fake force (Cd -134 on the toy car). The two are averaged.
    const pb = nwx * nwy * 16;
    buf.partA = dev.createBuffer({ size: pb, usage: S | GPUBufferUsage.COPY_SRC }); buf.partB = dev.createBuffer({ size: pb, usage: S | GPUBufferUsage.COPY_SRC });
    buf.read = dev.createBuffer({ size: 2 * pb, usage: GPUBufferUsage.MAP_READ | CD });
    const F = [buf.f0, buf.f1], Dy = [buf.d0, buf.d1];
    stepGroups();
    bg.init = E('init', [[0, buf.uni], [2, buf.f0], [3, buf.mask]]);
    bg.macro = F.map(f => E('macro', [[0, buf.uni], [1, f], [3, buf.mask], [7, buf.vel]]));
    bg.dye1 = Dy.map(d => E('dye1', [[0, buf.uni], [3, buf.mask], [7, buf.vel], [8, d], [10, buf.dyeU], [14, buf.tmp]]));
    bg.dye2 = [0, 1].map(d => E('dye2', [[0, buf.uni], [3, buf.mask], [7, buf.vel], [8, Dy[d]], [9, Dy[d ^ 1]], [10, buf.dyeU], [14, buf.tmp]]));
    bg.stream = E('stream', [[0, buf.uni], [3, buf.mask], [7, buf.vel], [10, buf.dyeU], [11, buf.pts]]);
    bg.draw = Dy.map(d => E('draw', [[0, buf.uni], [3, buf.mask], [5, buf.lut], [7, buf.vel], [8, d], [10, buf.dyeU]]));
    bg.mesh = E('mesh', [[0, buf.uni], [5, buf.lut], [6, buf.cam], [7, buf.vel]]);
    bg.lines = E('lines', [[0, buf.uni], [5, buf.lut], [6, buf.cam], [7, buf.vel], [11, buf.pts]]);
    bg.part = E('part', [[0, buf.uni], [3, buf.mask], [7, buf.vel], [10, buf.dyeU], [16, buf.pp], [17, buf.parU], [19, buf.ph]]);
    bg.dots = E('dots', [[0, buf.uni], [5, buf.lut], [6, buf.cam], [7, buf.vel], [16, buf.pp], [17, buf.parU], [19, buf.ph]]);
    cur = dcur = 0;
    dev.popErrorScope().then(er => { if (er && an === allocN) sizeErr = 'Not enough GPU memory for this grid. Use a coarser grid.'; });
  }
  const E = (l, b) => dev.createBindGroup({ layout: pipe[l].getBindGroupLayout(0), entries: b.map(([i, r]) => ({ binding: i, resource: r.createView ? r.createView() : { buffer: r } })) });
  function stepGroups() {   // the step reads the wall distances too, so it is rebuilt whenever setQ replaces them
    bg.step = [E('step', [[0, buf.uni], [1, buf.f0], [2, buf.f1], [3, buf.mask], [4, buf.partA], [12, buf.qidx], [13, buf.qbuf], [14, buf.omw], [18, buf.wh]]),
               E('step', [[0, buf.uni], [1, buf.f1], [2, buf.f0], [3, buf.mask], [4, buf.partB], [12, buf.qidx], [13, buf.qbuf], [14, buf.omw], [18, buf.wh]])];
  }
  // curved walls: qidx (Int32Array, one per cell: row or -1) and qbuf (Float32Array, 19 per row); from the STL on the CPU
  function setQ(qidx, qbuf) {
    if (sizeErr) return;
    dev.queue.writeBuffer(buf.qidx, 0, qidx);
    buf.qbuf.destroy(); buf.qbuf = dev.createBuffer({ size: Math.max(76, qbuf.byteLength), usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    if (qbuf.length) dev.queue.writeBuffer(buf.qbuf, 0, qbuf);
    buf.omw.destroy(); buf.omw = dev.createBuffer({ size: Math.max(16, qbuf.length / 19 * 16), usage: GPUBufferUsage.STORAGE });   // zeros: no om yet
    stepGroups();
  }
  // the STL for the 3D view: Float32Array of [x, y, z, nx, ny, nz] per vertex, in cell coordinates
  let meshN = 0;
  function setMesh(v) {
    buf.mesh?.destroy(); meshN = v.length / 6;
    buf.mesh = dev.createBuffer({ size: Math.max(24, v.byteLength), usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
    if (v.length) dev.queue.writeBuffer(buf.mesh, 0, v);
  }
  // moment point (cells) and wheels: [{ x, y, r, w, z0, z1 }], w = spin (road speed / radius); kept here so every setUni has them
  let mref = [0, 0], nwh = 0;
  function setRef(x, y) { mref = [x, y]; }
  function setWheels(list) {
    const a = new Float32Array(64); list.slice(0, 8).forEach((h, k) => a.set([h.x, h.y, h.r, h.w, h.z0, h.z1, 0, 0], k * 8));
    nwh = Math.min(8, list.length); dev.queue.writeBuffer(buf.wh, 0, a);
  }
  function setUni(o) {
    uu[0] = dims[0]; uu[1] = dims[1]; uu[2] = dims[2]; uu[3] = dims[0] * dims[1] * dims[2];
    uf[4] = o.U; uf[5] = o.tau0 || 0.6; uf[6] = o.K || 0; uf[7] = o.view || 0; uu[8] = o.axis || 0; uu[9] = o.k || 0; uu[10] = o.pw || 1; uu[11] = o.ph || 1;
    uf[12] = mref[0]; uf[13] = mref[1]; uf[14] = nwh; uf[15] = o.nup || 0;
    dev.queue.writeBuffer(buf.uni, 0, uni);
  }
  // smoke rake + switch, shared by the smoke pass, the streamlines and both views
  let rake = { y0: 0, h: 1, nl: 1, z0: 0, zw: 1, nzl: 1, smoke: 0, dots: 0, pulse: false };   // dots: how many smoke dots
  function setRake(r) { rake = r; dyeU.set([r.y0, r.h, Math.max(1, r.nl), r.z0, r.zw, Math.max(1, r.nzl), 8, r.smoke ? 1 : 0]); dev.queue.writeBuffer(buf.dyeU, 0, dyeU); }
  function reset(mask, U) {   // mask: Uint8Array (0 air, 1 solid, 2 sealed hole)
    if (sizeErr) return;   // grid too big: no buffers (step and draw skip too)
    dev.queue.writeBuffer(buf.mask, 0, Uint32Array.from(mask)); setUni({ U });
    const n = dims[0] * dims[1] * dims[2], z = new Float32Array(n); dev.queue.writeBuffer(buf.d0, 0, z); dev.queue.writeBuffer(buf.d1, 0, z);
    const pp = new Float32Array(NPMAX * 4), life = 1.5 * dims[0] / U;   // dots wait a random part of a lifetime: a steady stream, not one wall
    for (let i = 3; i < pp.length; i += 4) pp[i] = -Math.random() * life;
    dev.queue.writeBuffer(buf.pp, 0, pp); tcount = 0;
    const e = dev.createCommandEncoder(), pass = e.beginComputePass();
    pass.setPipeline(pipe.init); pass.setBindGroup(0, bg.init); pass.dispatchWorkgroups(nwx, nwy); pass.end();
    dev.queue.submit([e.finish()]); cur = dcur = 0; dyeCount = 0; velFresh = false; gen++;
  }
  const computePass = (e, p, g, x, y = 1) => { const pass = e.beginComputePass(); pass.setPipeline(p); pass.setBindGroup(0, g); pass.dispatchWorkgroups(x, y); pass.end(); };
  // n steps (smoke moves every 8), then the total force on the part (lattice units) once the GPU has finished them
  async function step(n, o) {
    if (busy || sizeErr) return null; busy = true;
    try {
      setUni(o);
      // each smoke-dot pass gets its own step count (copied into parU just before it), so puffs keep their rhythm in long batches
      const np = Math.min(NPMAX, rake.dots | 0), life = 1.5 * dims[0] / o.U, stage = new Float32Array(1024 * 4); let kp = 0;
      const e = dev.createCommandEncoder();
      for (let s = 0; s < n; s++) {
        computePass(e, pipe.step, bg.step[cur], nwx, nwy); cur ^= 1;
        if (rake.smoke && ++dyeCount >= 8) {
          computePass(e, pipe.macro, bg.macro[cur], nwx, nwy);
          computePass(e, pipe.dye1, bg.dye1[dcur], nwx, nwy); computePass(e, pipe.dye2, bg.dye2[dcur], nwx, nwy); dcur ^= 1; dyeCount = 0;
          if (np) {
            const k = Math.min(kp++, 1023); stage.set([np, tcount + s + 1, rake.pulse ? 1 : 0, life], k * 4);
            e.copyBufferToBuffer(buf.parStage, k * 16, buf.parU, 0, 16); computePass(e, pipe.part, bg.part, Math.ceil(np / 64));
          }
        }
      }
      if (kp) dev.queue.writeBuffer(buf.parStage, 0, stage, 0, Math.min(kp, 1024) * 4);   // lands before this batch is submitted
      tcount += n;
      velFresh = false;
      const pb = nwx * nwy * 16;
      e.copyBufferToBuffer(buf.partA, 0, buf.read, 0, pb); e.copyBufferToBuffer(buf.partB, 0, buf.read, pb, pb);
      dev.queue.submit([e.finish()]);
      const g = gen, rd = buf.read;
      try { await rd.mapAsync(GPUMapMode.READ); } catch { return null; }   // alloc destroyed it meanwhile
      if (g !== gen) { rd.unmap(); return null; }                           // a reset came in: this force is the old run's
      const a = new Float32Array(rd.getMappedRange()); let fx = 0, fy = 0, fz = 0, m = 0;
      for (let i = 0; i < a.length; i += 4) { fx += a[i]; fy += a[i + 1]; fz += a[i + 2]; m += a[i + 3]; }
      rd.unmap();
      return { fx: fx / 2, fy: fy / 2, fz: fz / 2, m: m / 2 };   // mean of the last even and last odd step; m = moment about z
    } finally { busy = false; }
  }
  function sizeCanvas(w, h) {
    if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
    if (!depthTex || depthTex.width !== w || depthTex.height !== h) { depthTex?.destroy(); depthTex = dev.createTexture({ size: [w, h], format: 'depth24plus', usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING }); bg.ray = null; }
  }
  // o: { U, view 0/1/2, axis 0/1/2, k } for a slice, or { U, iso: { yaw, pitch, zoom, w, h, cp, lines } } for the 3D view
  function draw(o) {
    if (sizeErr) return Promise.resolve();
    const [nx, ny, nz] = dims, e = dev.createCommandEncoder();
    if (!o.iso) {
      const [pw, ph] = o.axis === 0 ? [nx, ny] : o.axis === 1 ? [nx, nz] : [nz, ny];
      sizeCanvas(pw, ph); setUni({ ...o, pw, ph });
      if (!velFresh) { computePass(e, pipe.macro, bg.macro[cur], nwx, nwy); velFresh = true; }
      const pass = e.beginRenderPass({ colorAttachments: [{ view: ctx.getCurrentTexture().createView(), loadOp: 'clear', storeOp: 'store', clearValue: [0, 0, 0, 1] }] });
      pass.setPipeline(pipe.draw); pass.setBindGroup(0, bg.draw[dcur]); pass.draw(3); pass.end();
    } else {
      const I = o.iso, w = I.w, h = I.h; sizeCanvas(w, h); setUni({ ...o, pw: w, ph: h });
      // orbit camera around the tunnel centre; orthographic, so it reads like an isometric drawing
      const cy = Math.cos(I.yaw), sy = Math.sin(I.yaw), cp = Math.cos(I.pitch), sp = Math.sin(I.pitch);
      const f = [-cp * sy, -sp, -cp * cy], r = norm([f[2], 0, -f[0]]), u = cross(f, r), tg = I.target || [nx / 2, ny * .35, nz / 2], D0 = 4 * (nx + ny + nz);
      camU.set([tg[0] - f[0] * D0, tg[1] - f[1] * D0, tg[2] - f[2] * D0, (I.half || nx * .32) / I.zoom, ...r, w / h, ...u, I.cp ? 1 : 0, ...f, 2 * D0, ...tg, 0]);
      dev.queue.writeBuffer(buf.cam, 0, camU);
      if (!velFresh) { computePass(e, pipe.macro, bg.macro[cur], nwx, nwy); velFresh = true; }
      if (I.lines) computePass(e, pipe.stream, bg.stream, Math.ceil(rake.nl * rake.nzl / 64));
      const color = ctx.getCurrentTexture().createView(), depth = depthTex.createView();
      let pass = e.beginRenderPass({ colorAttachments: [{ view: color, loadOp: 'clear', storeOp: 'store', clearValue: [0, 0, 0, 0] }],
        depthStencilAttachment: { view: depth, depthClearValue: 1, depthLoadOp: 'clear', depthStoreOp: 'store' } });
      if (meshN) { pass.setPipeline(pipe.mesh); pass.setBindGroup(0, bg.mesh); pass.setVertexBuffer(0, buf.mesh); pass.draw(meshN); }
      pass.end();
      pass = e.beginRenderPass({ colorAttachments: [{ view: color, loadOp: 'load', storeOp: 'store' }] });   // floor, reads the mesh depth
      pass.setPipeline(pipe.ray); bg.ray ||= E('ray', [[0, buf.uni], [6, buf.cam], [15, depthTex]]);
      pass.setBindGroup(0, bg.ray); pass.draw(3); pass.end();
      const np = rake.smoke ? Math.min(NPMAX, rake.dots | 0) : 0;
      if (I.lines || np) {
        pass = e.beginRenderPass({ colorAttachments: [{ view: color, loadOp: 'load', storeOp: 'store' }], depthStencilAttachment: { view: depth, depthLoadOp: 'load', depthStoreOp: 'store' } });
        if (np) { pass.setPipeline(pipe.dots); pass.setBindGroup(0, bg.dots); pass.draw(np * 2 * (TK - 1)); }
        if (I.lines) { pass.setPipeline(pipe.lines); pass.setBindGroup(0, bg.lines); pass.draw(Math.max(1, rake.nl) * Math.max(1, rake.nzl) * 2 * (NPT - 1)); }
        pass.end();
      }
    }
    dev.queue.submit([e.finish()]);
    return dev.queue.onSubmittedWorkDone();
  }
  const norm = v => { const l = Math.hypot(...v) || 1; return v.map(x => x / l); };
  const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  return { init, alloc, reset, step, draw, setLut, setRake, setQ, setMesh, setRef, setWheels, get err() { return err || sizeErr; }, get dims() { return dims; } };
})();

// STL triangles -> solid cells. A ray along x through every (y, z) cell centre; each hit adds +1 entering / -1 leaving
// (from the triangle's facing), and cells where the running count is not 0 are solid. Unlike even-odd parity this joins
// overlapping bodies (the toy car's tyres and axles overlap its body: parity hollowed those parts out).
// tris: Float32Array of already placed vertices (x along flow, y up, z depth, in cells). Needs closed (watertight) bodies.
window.voxelize3 = function (tris, nx, ny, nz) {
  const solid = new Uint8Array(nx * ny * nz), hits = Array.from({ length: ny * nz }, () => []);
  for (let t = 0; t < tris.length; t += 9) {
    const ax = tris[t], ay = tris[t + 1], az = tris[t + 2], bx = tris[t + 3], by = tris[t + 4], bz = tris[t + 5], cx = tris[t + 6], cy = tris[t + 7], cz = tris[t + 8];
    const y0 = Math.max(0, Math.ceil(Math.min(ay, by, cy) - .5)), y1 = Math.min(ny - 1, Math.floor(Math.max(ay, by, cy) - .5));
    const z0 = Math.max(0, Math.ceil(Math.min(az, bz, cz) - .5)), z1 = Math.min(nz - 1, Math.floor(Math.max(az, bz, cz) - .5));
    const d = (by - ay) * (cz - az) - (bz - az) * (cy - ay); if (Math.abs(d) < 1e-12) continue;   // edge-on to the ray
    for (let y = y0; y <= y1; y++) for (let z = z0; z <= z1; z++) {
      const py = y + .5 + 1.3e-5, pz = z + .5 + 1.7e-5;   // tiny offset: rays never hit a shared edge exactly
      const u = ((py - ay) * (cz - az) - (pz - az) * (cy - ay)) / d, v = ((by - ay) * (pz - az) - (bz - az) * (py - ay)) / d;
      if (u < 0 || v < 0 || u + v > 1) continue;
      hits[y + ny * z].push([ax + u * (bx - ax) + v * (cx - ax), d < 0 ? 1 : -1]);   // d = normal's x part: < 0 faces the ray
    }
  }
  for (let y = 0; y < ny; y++) for (let z = 0; z < nz; z++) {
    const h = hits[y + ny * z]; if (h.length < 2) continue; h.sort((a, b) => a[0] - b[0]);
    let w = 0;
    for (let j = 0; j + 1 < h.length; j++) {
      w += h[j][1]; if (w === 0) continue;   // != 0 also works for a mesh whose normals all point inward
      const xa = Math.max(0, Math.ceil(h[j][0] - .5)), xb = Math.min(nx - 1, Math.floor(h[j + 1][0] - .5));
      for (let x = xa; x <= xb; x++) solid[x + nx * (y + ny * z)] = 1;
    }
  }
  return solid;
};
