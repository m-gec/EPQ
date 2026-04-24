
struct VSOut {
  @builtin(position) position : vec4<f32>,
  @location(0) uv : vec2<f32>,
};

@vertex
fn vs(@builtin(vertex_index) vi : u32) -> VSOut {
  var pos = array<vec2<f32>, 3>(
    vec2<f32>(-1.0, -1.0),
    vec2<f32>( 3.0, -1.0),
    vec2<f32>(-1.0,  3.0)
  );
  let p = pos[vi];

  var o : VSOut;
  o.position = vec4<f32>(p.x, p.y, 0.0, 1.0);

  /*
  let uv = vec2<f32>(0.5 * p.x + 0.5, 0.5 * p.y + 0.5);
  o.uv = clamp(uv, vec2<f32>(0.0, 0.0), vec2<f32>(1.0, 1.0));
  */
  o.uv = vec2<f32>(p.x/2 + 0.5, p.y/2.0 + 0.5);
  return o;
}


@group(0) @binding(0) var s : sampler;
@group(0) @binding(1) var t : texture_2d<f32>;

@fragment
fn fs(@location(0) uv : vec2<f32>) -> @location(0) vec4<f32> {
  return textureSampleLevel(t, s, uv, 0.0);
}
