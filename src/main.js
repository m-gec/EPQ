import { initWebGPU, withErrorScopes } from './gpu/device.js';
import { Pointer } from './input/pointer.js';
import { SPHSim } from './sim/sph.js';
import { StableFluidsSim } from './sim/stablefluids.js';


const canvas = document.getElementById('gfx');
const btnSPH = document.getElementById('btn-sph');
const btnGrid = document.getElementById('btn-grid');


// -----------------------------------------------------------------------------
// functions
// -----------------------------------------------------------------------------

function setMode(mode) {
    current = mode;
    btnSPH.classList.toggle('active', mode === 'sph');
    btnGrid.classList.toggle('active', mode === 'grid');
}


// -----------------------------------------------------------------------------
// canvas initialisation
// -----------------------------------------------------------------------------



const { device, context, format, configure } = await initWebGPU(canvas);
const pointer = new Pointer(canvas);


let current = 'sph';
let sph = new SPHSim(device, context, format, canvas);
let grid = new StableFluidsSim(device, context, format, canvas);

await Promise.all([sph.ready, grid.ready]);


btnSPH.addEventListener('click', () => setMode('sph'));
btnGrid.addEventListener('click', () => setMode('grid'));


//handle window resizing
function onResize() {
    configure();
    sph.resize(canvas.width, canvas.height);
    grid.resize(canvas.width, canvas.height);
}
window.addEventListener('resize', onResize);
onResize();

//input guard prevents a crash bug
document.addEventListener('touchend', e => e.preventDefault(), { passive: false});


// -----------------------------------------------------------------------------
// main loop
// -----------------------------------------------------------------------------

let prev = performance.now();
function frame(t) {
    const dt = Math.min(0.033, (t - prev) / 1000); //clamp large timesteps
    prev = t;


    const encoder = device.createCommandEncoder();
    const view = context.getCurrentTexture().createView();

    void withErrorScopes(device, async () => {
        if (current === 'sph') {
            sph.update(encoder, dt, pointer);
            sph.render(encoder, view);
        } else {
            grid.update(encoder, dt, pointer);
            grid.render(encoder, view);
        }

        device.queue.submit([encoder.finish()]);
    });

    requestAnimationFrame(frame);
}
requestAnimationFrame(frame);