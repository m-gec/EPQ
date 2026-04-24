

export async function initWebGPU(canvas) {
  if (!('gpu' in navigator)) {
    throw new Error('WebGPU not supported. Use Chrome/Edge/Arc/Firefox Nightly with WebGPU enabled.');
  }

  const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) throw new Error('Failed to get GPU adapter.');


  const device = await adapter.requestDevice({
    requiredFeatures: [],
    requiredLimits: {
      maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
      maxBufferSize: adapter.limits.maxBufferSize,
    },
  });

  //throw errors
  device.addEventListener('uncapturederror', (e) => {
    console.error('[WebGPU] Uncaptured error:', e.error?.message ?? e);
  });
  device.lost.then((info) => {
    console.error('[WebGPU] Device lost:', info.message, 'reason:', info.reason);
  });


  const context = canvas.getContext('webgpu');
  let format = navigator.gpu.getPreferredCanvasFormat(); //fallback if HDR is unsupported


  function configure() {
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const width = Math.max(1, Math.floor(canvas.clientWidth * dpr));
    const height = Math.max(1, Math.floor(canvas.clientHeight * dpr));
    canvas.width = width; canvas.height = height;
    
    try {
      context.configure({
        device,
        format: 'rgba16float',             // HDR swapchain
        colorSpace: 'display-p3',          // wide gamut
        alphaMode: 'opaque',
        toneMapping: { mode: 'extended' }, // allow >1.0 colour values to reach the screen
      });
      format = 'rgba16float';
    } catch (e) { //fallback if HDR is unsupported
      context.configure({
        device,
        format,
        colorSpace: 'srgb',
        alphaMode: 'premultiplied',
      });
    }
  }


  configure();
  return { device, context, format, configure };
}


//compile wgsl shader code and print diagnostics; throw if there are errors
export async function createShaderModule(device, url) {
  const code = await fetch(url).then(r => r.text());
  const module = device.createShaderModule({ code });

  const info = await module.getCompilationInfo();
  if (info.messages.length) {
    console.groupCollapsed(`[WGSL] ${url} — ${info.messages.length} messages`);
    for (const m of info.messages) {
      const log = m.type === 'error' ? console.error : console.warn;
      log(`${m.type.toUpperCase()} ${m.lineNum}:${m.linePos} ${m.message}`);
    }
    console.groupEnd();
  }
  if (info.messages.some(m => m.type === 'error')) {
    throw new Error(`WGSL compile failed: ${url}`);
  }

  return module;
}

// capture validation/OOM/internal errors around an async block
export async function withErrorScopes(device, fn) {
  device.pushErrorScope('validation');
  device.pushErrorScope('out-of-memory');
  device.pushErrorScope('internal');
  try {
    return await fn();
  } finally {
    const internal = await device.popErrorScope();
    const oom = await device.popErrorScope();
    const validation = await device.popErrorScope();
    if (validation) console.error('[WebGPU] Validation error:', validation.message);
    if (oom) console.error('[WebGPU] Out-of-memory:', oom.message);
    if (internal) console.error('[WebGPU] Internal error:', internal.message);
  }
}


export function createSampler(device) {
  return device.createSampler({ addressModeU: 'clamp-to-edge', addressModeV: 'clamp-to-edge', magFilter: 'linear', minFilter: 'linear' });
}