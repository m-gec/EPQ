
// -----------------------------------------------------------------------------
// uniforms and data
// -----------------------------------------------------------------------------

struct Params {
  size : vec2<f32>,
  canvas : vec2<f32>,
  dt_diss_visc_minv : vec4<f32>, // dt, dissipation, viscosity, invMinDim
  forcePos : vec2<f32>,
  forceRS : vec2<f32>,           // radius, strength
  dyeAmt_down : vec2<f32>,       // dye amount, pointer down
  pointerDelta : vec2<f32>,      // in grid cells per frame
};

@group(0) @binding(0) var s_lin : sampler;
@group(0) @binding(3) var<uniform> U  : Params;


// -----------------------------------------------------------------------------
// helper functions
// -----------------------------------------------------------------------------

fn gridSize(u : Params) -> vec2<i32> {
  return vec2<i32>(i32(u.size.x), i32(u.size.y));
}

fn clampPos(p : vec2<f32>, sz : vec2<f32>) -> vec2<f32> {
  let lo = vec2<f32>(0.5, 0.5);
  let hi = vec2<f32>(sz.x - 0.5, sz.y - 0.5);
  return clamp(p, lo, hi);
}

fn uvFromPos(p : vec2<f32>, sz : vec2<f32>) -> vec2<f32> {
  return vec2<f32>(p.x / sz.x, p.y / sz.y);
}

fn expDecay(k : f32, dt : f32) -> f32 {
  return exp(-k * dt);
}

/* coordinate remapping */
fn normToGrid(n : vec2<f32>, sz : vec2<f32>) -> vec2<f32> {
  return vec2<f32>(n.x * sz.x, (1.0 - n.y) * sz.y);
}

/* masking */
// mask's x and y are 0 on left/right/bottom/top edges (zero normal vx there), 1 elsewhere.
fn borderMask(i : vec2<i32>, sz : vec2<i32>) -> vec2<f32> {
  let atL = i.x == 0;
  let atR = i.x == (sz.x - 1);
  let atB = i.y == (sz.y - 1);
  let atT = i.y == 0;//(sz.y - 1);

  var maskX = 1.0;
  if (atL || atR) { maskX = 0.0; }

  var maskY = 1.0;
  if (atB || atT) { maskY = 0.0; }

  return vec2<f32>(maskX, maskY);
}

fn smoothRadialWeight(p : vec2<f32>, c : vec2<f32>, r : f32) -> f32 {
  let d = length(vec2<f32>(p.x - c.x, p.y - c.y));
  return smoothstep(r, 0.0, d); // 1 at center, 0 at radius
}


// -----------------------------------------------------------------------------
// compute shaders
// -----------------------------------------------------------------------------


// advect velocity

@group(0) @binding(1) var advV_srcVel : texture_2d<f32>;
@group(0) @binding(2) var advV_dstVel : texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(16, 16, 1)
fn advectVelocity(@builtin(global_invocation_id) gid : vec3<u32>) {
  let sz = gridSize(U);
  let i = vec2<i32>(i32(gid.x), i32(gid.y));
  if (i.x >= sz.x || i.y >= sz.y) { return; }

  let dt = U.dt_diss_visc_minv.x;
  let visc = U.dt_diss_visc_minv.z;

  let posC = vec2<f32>(f32(i.x) + 0.5, f32(i.y) + 0.5); //cell centre
  let uvC = uvFromPos(posC, U.size);
  let velC = textureSampleLevel(advV_srcVel, s_lin, uvC, 0.0).xy;

  let back = vec2<f32>(posC.x - dt * velC.x, posC.y - dt * velC.y);
  let posBT = clampPos(back, U.size);
  let uvBT = uvFromPos(posBT, U.size);

  var v = textureSampleLevel(advV_srcVel, s_lin, uvBT, 0.0).xy;

  let decay = expDecay(visc, dt);
  v = vec2<f32>(v.x * decay, v.y * decay);

  let fpos = normToGrid(U.forcePos, U.size);
  if (U.dyeAmt_down.y > 0.5) {
    let w = smoothRadialWeight(posC, fpos, U.forceRS.x);
    v = vec2<f32>(
      v.x + w * U.forceRS.y * U.pointerDelta.x,
      v.y + w * U.forceRS.y * U.pointerDelta.y
    );
  }

  let mask = borderMask(i, sz);
  v = vec2<f32>(v.x * mask.x, v.y * mask.y);
  
  textureStore(advV_dstVel, i, vec4<f32>(v.x, v.y, 0.0, 1.0));
}


// divergence

@group(0) @binding(1) var div_srcVel : texture_2d<f32>;
@group(0) @binding(2) var div_dst    : texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(16, 16, 1)
fn computeDivergence(@builtin(global_invocation_id) gid : vec3<u32>) {
  let sz = gridSize(U);
  let i = vec2<i32>(i32(gid.x), i32(gid.y));
  if (i.x >= sz.x || i.y >= sz.y) { return; }

  let ixL = max(i.x - 1, 0);
  let ixR = min(i.x + 1, sz.x - 1);
  let iyB = max(i.y - 1, 0);
  let iyT = min(i.y + 1, sz.y - 1);

  let vL = textureLoad(div_srcVel, vec2<i32>(ixL, i.y), 0).xy;
  let vR = textureLoad(div_srcVel, vec2<i32>(ixR, i.y), 0).xy;
  let vB = textureLoad(div_srcVel, vec2<i32>(i.x, iyB), 0).xy;
  let vT = textureLoad(div_srcVel, vec2<i32>(i.x, iyT), 0).xy;

  let div = 0.5 * ((vR.x - vL.x) + (vT.y - vB.y));
  textureStore(div_dst, i, vec4<f32>(div, 0.0, 0.0, 1.0));
}


// jacobi pressure

@group(0) @binding(1) var jac_div    : texture_2d<f32>;
@group(0) @binding(2) var jac_srcPrs : texture_2d<f32>;
@group(0) @binding(4) var jac_dstPrs : texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(16, 16, 1)
fn jacobiPressure(@builtin(global_invocation_id) gid : vec3<u32>) {
  let sz = gridSize(U);
  let i = vec2<i32>(i32(gid.x), i32(gid.y));
  if (i.x >= sz.x || i.y >= sz.y) { return; }

  let ixL = max(i.x - 1, 0);
  let ixR = min(i.x + 1, sz.x - 1);
  let iyB = max(i.y - 1, 0);
  let iyT = min(i.y + 1, sz.y - 1);

  let pL = textureLoad(jac_srcPrs, vec2<i32>(ixL, i.y), 0).x;
  let pR = textureLoad(jac_srcPrs, vec2<i32>(ixR, i.y), 0).x;
  let pB = textureLoad(jac_srcPrs, vec2<i32>(i.x, iyB), 0).x;
  let pT = textureLoad(jac_srcPrs, vec2<i32>(i.x, iyT), 0).x;

  let b  = textureLoad(jac_div, i, 0).x;

  let p = 0.25 * (pL + pR + pB + pT - b);
  textureStore(jac_dstPrs, i, vec4<f32>(p, 0.0, 0.0, 1.0));
}


// project

@group(0) @binding(1) var prj_srcVel : texture_2d<f32>;
@group(0) @binding(2) var prj_srcPrs : texture_2d<f32>;
@group(0) @binding(4) var prj_dstVel : texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(16, 16, 1)
fn project(@builtin(global_invocation_id) gid : vec3<u32>) {
  let sz = gridSize(U);
  let i = vec2<i32>(i32(gid.x), i32(gid.y));
  if (i.x >= sz.x || i.y >= sz.y) { return; }

  let ixL = max(i.x - 1, 0);
  let ixR = min(i.x + 1, sz.x - 1);
  let iyB = max(i.y - 1, 0);
  let iyT = min(i.y + 1, sz.y - 1);

  let pL = textureLoad(prj_srcPrs, vec2<i32>(ixL, i.y), 0).x;
  let pR = textureLoad(prj_srcPrs, vec2<i32>(ixR, i.y), 0).x;
  let pB = textureLoad(prj_srcPrs, vec2<i32>(i.x, iyB), 0).x;
  let pT = textureLoad(prj_srcPrs, vec2<i32>(i.x, iyT), 0).x;

  let grad = vec2<f32>(0.5 * (pR - pL), 0.5 * (pT - pB));
  var v = textureLoad(prj_srcVel, i, 0).xy;
  v = vec2<f32>(v.x - grad.x, v.y - grad.y);

  let mask = borderMask(i, sz);
  v = vec2<f32>(v.x * mask.x, v.y * mask.y);

  textureStore(prj_dstVel, i, vec4<f32>(v.x, v.y, 0.0, 1.0));
}


// advect scalar (dye)

@group(0) @binding(1) var advS_srcVel : texture_2d<f32>;
@group(0) @binding(2) var advS_srcDye : texture_2d<f32>;
@group(0) @binding(4) var advS_dstDye : texture_storage_2d<rgba16float, write>;

const color_limit = 2.0; //caps in HDR range

@compute @workgroup_size(16, 16, 1)
fn advectScalar(@builtin(global_invocation_id) gid : vec3<u32>) {
  let sz = gridSize(U);
  let i = vec2<i32>(i32(gid.x), i32(gid.y));
  if (i.x >= sz.x || i.y >= sz.y) { return; }

  let dt = U.dt_diss_visc_minv.x;
  let diss = U.dt_diss_visc_minv.y;

  let posC = vec2<f32>(f32(i.x) + 0.5, f32(i.y) + 0.5); //cell centre
  let uvC = uvFromPos(posC, U.size);
  let vel = textureSampleLevel(advS_srcVel, s_lin, uvC, 0.0).xy;

  let back = vec2<f32>(posC.x - dt * vel.x, posC.y - dt * vel.y);
  let posBT = clampPos(back, U.size);
  let uvBT = uvFromPos(posBT, U.size);

  var dye = textureSampleLevel(advS_srcDye, s_lin, uvBT, 0.0);

  let decay = expDecay(diss, dt);
  dye = vec4<f32>(dye.x * decay, dye.y * decay, dye.z * decay, dye.w);

  let t = U.dt_diss_visc_minv.w; // using time stored in U.dt_diss_visc_minv.w
  let c0 = 0.0;
  let c1 = 2.0943951;
  let c2 = 4.1887902;

  let colX = 0.5 + 0.5 * sin(t + c0);
  let colY = 0.5 + 0.5 * sin(t + c1);
  let colZ = 0.5 + 0.5 * sin(t + c2);

  let fpos2 = normToGrid(U.forcePos, U.size);
  if (U.dyeAmt_down.y > 0.5) {
  let w = smoothRadialWeight(posC, fpos2, U.forceRS.x);
  let add = U.dyeAmt_down.x * w;
  dye = vec4<f32>(
      dye.x + add * colX * (color_limit - dye.x),
      dye.y + add * colY * (color_limit - dye.y),
      dye.z + add * colZ * (color_limit - dye.z),
      1.0
  );
  }

  textureStore(advS_dstDye, i, dye);
}
