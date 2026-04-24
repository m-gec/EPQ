// -----------------------------------------------------------------------------
// uniforms and data
// -----------------------------------------------------------------------------

struct Particle {
    pos: vec2<f32>,
    vel: vec2<f32>,
};

struct Params {
    dt: f32,
    h: f32,
    mass: f32,
    restDensity: f32,
    stiffness: f32,
    viscosity: f32,
    boundsW: f32,
    boundsH: f32,
    gravityX: f32,
    gravityY: f32,
    mouseX: f32,
    mouseY: f32,
    mouseRadius: f32,
    mouseStrength: f32,
    N: f32,
    pointerDown: f32,
    gridW: f32,
    gridH: f32,
    maxCellParticles: f32,
    _pad0: f32,
};


@group(0) @binding(0) var<storage, read> inParticles: array<Particle>;
@group(0) @binding(1) var<storage, read_write> densities: array<f32>;
@group(0) @binding(2) var<storage, read_write> cellCounts: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read_write> cellParticles: array<u32>;
@group(0) @binding(4) var<uniform> params: Params;

@group(0) @binding(0) var<storage, read> inP2: array<Particle>;
@group(0) @binding(1) var<storage, read_write> outP2: array<Particle>;
@group(0) @binding(2) var<storage, read> dens2: array<f32>;
@group(0) @binding(3) var<storage, read_write> cellCounts2: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read> cellParticles2: array<u32>;
@group(0) @binding(5) var<uniform> params2: Params;

@group(0) @binding(0) var<storage, read_write> clearCellCounts: array<atomic<u32>>;
@group(0) @binding(1) var<uniform> clearParams: Params;

@group(0) @binding(0) var<storage, read> gridParticles: array<Particle>;
@group(0) @binding(1) var<storage, read_write> buildCellCounts: array<atomic<u32>>;
@group(0) @binding(2) var<storage, read_write> buildCellParticles: array<u32>;
@group(0) @binding(3) var<uniform> buildParams: Params;


// -----------------------------------------------------------------------------
// kernel functions
// -----------------------------------------------------------------------------

fn kernelW(r: f32, h: f32) -> f32 {
    let q = max(0.0, 1.0 - r / h);
    return q * q * q;
}

fn kernelGrad(rvec: vec2<f32>, h: f32) -> vec2<f32> {
    let r = length(rvec);
    if (r < 1e-5) { return vec2(0.0, 0.0); }
    let q = max(0.0, 1.0 - r / h);
    return (-3.0 * q * q / h) * (rvec / r);
}

fn kernelLaplacian(r: f32, h: f32) -> f32 {
    let q = max(0.0, 1.0 - r / h);
    return 6.0 * q / (h * h);
}

fn clampCell(v: i32, maxV: i32) -> i32 {
  return max(0, min(v, maxV));
}

fn cellIndexFromPos(pos: vec2<f32>, gridW: u32, gridH: u32, h: f32) -> u32 {
    let cx = u32(clampCell(i32(floor(pos.x / h)), i32(gridW) - 1));
    let cy = u32(clampCell(i32(floor(pos.y / h)), i32(gridH) - 1));
    return cy * gridW + cx;
}


// -----------------------------------------------------------------------------
// compute shaders
// -----------------------------------------------------------------------------

@compute @workgroup_size(128)
fn clearGrid(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let cellCount = u32(clearParams.gridW) * u32(clearParams.gridH);
    if (i >= cellCount) { return; }
    atomicStore(&clearCellCounts[i], 0u);
}

@compute @workgroup_size(128)
fn buildGrid(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let N = u32(buildParams.N);
    if (i >= N) { return; }

    let gridW = u32(buildParams.gridW);
    let gridH = u32(buildParams.gridH);
    let maxCell = u32(buildParams.maxCellParticles);

    let p = gridParticles[i].pos;
    let cidx = cellIndexFromPos(p, gridW, gridH, buildParams.h);
    let offset = atomicAdd(&buildCellCounts[cidx], 1u);

    if (offset < maxCell) {
      let base = cidx * maxCell;
      buildCellParticles[base + offset] = i;
    }
}

@compute @workgroup_size(128)
fn computeDensity(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let N = u32(params.N);
    if (i >= N) { return; }

    let pi = inParticles[i].pos;
    let gridW = u32(params.gridW);
    let gridH = u32(params.gridH);
    let maxCell = u32(params.maxCellParticles);

    let cx = clampCell(i32(floor(pi.x / params.h)), i32(gridW) - 1);
    let cy = clampCell(i32(floor(pi.y / params.h)), i32(gridH) - 1);

    var rho = 0.0;
    for (var oy: i32 = -1; oy <= 1; oy = oy + 1) {
      for (var ox: i32 = -1; ox <= 1; ox = ox + 1) {
        let nx = cx + ox;
        let ny = cy + oy;
        if (nx < 0 || ny < 0 || nx >= i32(gridW) || ny >= i32(gridH)) { continue; }

        let cidx = u32(ny) * gridW + u32(nx);
        let count = min(atomicLoad(&cellCounts[cidx]), maxCell);
        let base = cidx * maxCell;

        for (var k: u32 = 0u; k < count; k = k + 1u) {
          let j = cellParticles[base + k];
          let r = distance(pi, inParticles[j].pos);
          if (r < params.h) {
            rho = rho + params.mass * kernelW(r, params.h);
          }
        }
      }
    }

    densities[i] = max(rho, 1e-6);
}

@compute @workgroup_size(128)
fn integrate(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  let N = u32(params2.N);
  if (i >= N) { return; }

  let pi = inP2[i].pos;
  let vi = inP2[i].vel;
  let rhoi = max(dens2[i], 1e-6);
  let pressure_i = params2.stiffness * (rhoi - params2.restDensity);

  let gridW = u32(params2.gridW);
  let gridH = u32(params2.gridH);
  let maxCell = u32(params2.maxCellParticles);

  let cx = clampCell(i32(floor(pi.x / params2.h)), i32(gridW) - 1);
  let cy = clampCell(i32(floor(pi.y / params2.h)), i32(gridH) - 1);

  var force = vec2(0.0, 0.0);

  //apply gravity
  force = force + vec2(params2.gravityX, params2.gravityY) * params2.mass;


  // -----------------------------------------------------------------------------
  // mouse impulse (gaussian falloff)
  // -----------------------------------------------------------------------------

  if (params2.pointerDown > 0.5) {
    let rvec = pi - vec2(params2.mouseX, params2.mouseY);
    let r2 = dot(rvec, rvec);
    let rr = params2.mouseRadius * params2.mouseRadius;
    if (r2 < rr) {
      let falloff = exp(-r2 / (rr * 0.5));
      let dir = normalize(rvec + vec2(1e-6, 0.0));
      force = force + (-params2.mouseStrength * falloff) * dir;
    }
  }


  // -----------------------------------------------------------------------------
  // inter-particle interactions (neighborhood search over surrounding cells)
  // -----------------------------------------------------------------------------

  for (var oy: i32 = -1; oy <= 1; oy = oy + 1) {
    for (var ox: i32 = -1; ox <= 1; ox = ox + 1) {
      let nx = cx + ox;
      let ny = cy + oy;
      if (nx < 0 || ny < 0 || nx >= i32(gridW) || ny >= i32(gridH)) { continue; }

      let cidx = u32(ny) * gridW + u32(nx);
      let count = min(atomicLoad(&cellCounts2[cidx]), maxCell);
      let base = cidx * maxCell;

      for (var k: u32 = 0u; k < count; k = k + 1u) {
        let j = cellParticles2[base + k];
        if (j == i) { continue; }

        let pj = inP2[j].pos;
        let vj = inP2[j].vel;

        let rhoj = max(dens2[j], 1e-6);
        let rvec = pi - pj;

        let r = length(rvec);
        if (r < params2.h && r > 1e-5) {
          let pressure_j = params2.stiffness * (rhoj - params2.restDensity);
          let gradW = kernelGrad(rvec, params2.h);

          let fp = -params2.mass * (pressure_i / (rhoi * rhoi) + pressure_j / (rhoj * rhoj)) * gradW;

          let lapW = kernelLaplacian(r, params2.h);
          let fv = params2.viscosity * (vj - vi) * (params2.mass / rhoj) * lapW;
          force = force + fp + fv;
        }
      }
    }
  }

  //integrate
  var v = vi + (force / max(rhoi, 1e-6)) * params2.dt;
  var p = pi + v * params2.dt;


  // -----------------------------------------------------------------------------
  // boundary interactions (bounce or wraparound)
  // -----------------------------------------------------------------------------

  let damp = 0.5;

  if (p.x < 0.0) { p.x = 0.0; v.x = -v.x * damp; }
  if (p.y < 0.0) { p.y = 0.0; v.y = -v.y * damp; }
  if (p.x > params2.boundsW) { p.x = params2.boundsW; v.x = -v.x * damp; }
  if (p.y > params2.boundsH) { p.y = params2.boundsH; v.y = -v.y * damp; }
/*
  //wraparound (toroidal) borders with a small debounce margin
  let m = 2.0; //pixels
  if (p.x < -m) {
    p.x = params2.boundsW - m;
    v.x = 100.0;
  } else if (p.x > params2.boundsW + m) {
    p.x = m;
    v.x = 100.0;
  }

  //bounce particles on the horizontal boundaries only
  if (p.y < 0.0) { p.y = 0.0; v.y = -v.y * damp; }
  if (p.y > params2.boundsH) { p.y = params2.boundsH; v.y = -v.y * damp; }
*/


  /*if (p.y < -m) {
    p.y = params2.boundsH - m;
  } else if (p.y > params2.boundsH + m) {
    p.y = m;
  }*/

  // -----------------------------------------------------------------------------

  //update
  outP2[i].pos = p;
  outP2[i].vel = v;
}
