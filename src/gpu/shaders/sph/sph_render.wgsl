
// -----------------------------------------------------------------------------
// uniforms and data
// -----------------------------------------------------------------------------

struct Particle { pos: vec2<f32>, vel: vec2<f32> };
struct RenderU {
    dt: f32,
    h: f32,
    mass: f32, restDensity: f32,
    stiffness: f32, viscosity: f32, simW: f32, simH: f32,
    gx: f32, gy: f32, mx: f32, my: f32,
    mr: f32, ms: f32, N: f32, down: f32,
};


@group(0) @binding(0) var<storage, read> particles: array<Particle>;
@group(0) @binding(1) var<uniform> U: RenderU;


// -----------------------------------------------------------------------------
// vertex shader
// -----------------------------------------------------------------------------

struct VSOut { @builtin(position) pos: vec4<f32>, @location(0) uv: vec2<f32> };

@vertex //two triangles per particle (6 verts), encoded as a unit quad with uv in [0,1]
fn vs(@builtin(vertex_index) vid: u32, @builtin(instance_index) iid: u32) -> VSOut {
    let corner = array<vec2<f32>, 6>(
    vec2(0.0, 0.0), vec2(1.0, 0.0), vec2(1.0, 1.0),
    vec2(0.0, 0.0), vec2(1.0, 1.0), vec2(0.0, 1.0)
    )[vid];


    let p = particles[iid].pos; // in simulation pixels
    let r = 2.0; // quad half-size in pixels
    let px = ((p.x + (corner.x * 2.0 - 1.0) * r) / U.simW) * 2.0 - 1.0;
    let py = -(((p.y + (corner.y * 2.0 - 1.0) * r) / U.simH) * 2.0 - 1.0);

    var o: VSOut;
    o.pos = vec4(px, py, 0.0, 1.0);
    o.uv = corner;

    return o;
}


// -----------------------------------------------------------------------------
// fragment shader
// -----------------------------------------------------------------------------

@fragment // drawing particles as a round disc alpha using uv
fn fs(in: VSOut) -> @location(0) vec4<f32> { 
    let d = distance(in.uv, vec2(0.5, 0.5));
    let a = smoothstep(0.5, 0.45, d); // soft edge
    let col = vec3(0.6, 0.85, 1.0);

    return vec4(col * a, a);
}