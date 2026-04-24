import { createShaderModule } from '../gpu/device.js';


// -----------------------------------------------------------------------------
// settings
// -----------------------------------------------------------------------------

const count = 40000;
const mass = 2.8;

const viscosity = 3000.0;
const pressure = 800000.0;
const rest_density = 10.0;

const particle_radius = 0.1; //in pixels
const kernel_radius = 25.0;

const grab_radius = 100.0;
const grab_strength = 100000.0;

const gravity = [0.0, 500.0];
const initial_velocity = [0.0, 0.0];

const max_particles_per_cell = 128;

// -----------------------------------------------------------------------------



export class SPHSim {

    // -----------------------------------------------------------------------------
    // initialise
    // -----------------------------------------------------------------------------

    constructor(device, context, format, canvas) {
        this.device = device; this.context = context; this.format = format; this.canvas = canvas;
        this.N = count;
        this.radius = particle_radius;
        this.simWidth = canvas.width; // simulate in canvas pixel space for easy mapping
        this.simHeight = canvas.height;


        this.params = {
            dt: 0.016,
            h: kernel_radius,
            mass: mass,
            restDensity: rest_density,
            pressure: pressure,
            viscosity: viscosity,
            bounds: new Float32Array([this.simWidth, this.simHeight]),
            gravity: new Float32Array(gravity),
            mousePos: new Float32Array([0.0, 0.0]),
            mouseRadius: grab_radius,
            mouseStrength: grab_strength,
            N: count,
            pointerDown: 0,
            gridWidth: 1,
            gridHeight: 1,
            maxCellParticles: max_particles_per_cell,
        };

        this.uniformData = new Float32Array(20);


        this.#initBuffers();
        this.ready = this.#initPipelines();
    }

    async #initPipelines() {
        const compModule = await createShaderModule(this.device, './src/gpu/shaders/sph/sph.comp.wgsl');
        const rndModule = await createShaderModule(this.device, './src/gpu/shaders/sph/sph_render.wgsl');


        //uniform buffer layout, 16-byte aligned
        this.uniformSize = 16 * 8; // 128 bytes
        this.uniformBuf = this.device.createBuffer({ size: this.uniformSize, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });


        //set up compute passes -----------------------------------------------
        this.clearGridPipeline = this.device.createComputePipeline({
            layout: 'auto',
            compute: { module: compModule, entryPoint: 'clearGrid' }
        });

        this.buildGridPipeline = this.device.createComputePipeline({
            layout: 'auto',
            compute: { module: compModule, entryPoint: 'buildGrid' }
        });

        //density compute pass
        this.densityPipeline = this.device.createComputePipeline({
            layout: 'auto',
            compute: { module: compModule, entryPoint: 'computeDensity' }
        });

        //integrate compute pass
        this.integratePipeline = this.device.createComputePipeline({
            layout: 'auto',
            compute: { module: compModule, entryPoint: 'integrate' }
        });


        //render pipeline via instanced quads (compute one particle, render the same for all for free)
        this.renderPipeline = this.device.createRenderPipeline({
            layout: 'auto',
            vertex: { module: rndModule, entryPoint: 'vs' },
            fragment: { module: rndModule, entryPoint: 'fs', targets: [{
                format: this.format,
                //enable standard premultiplied alpha blending
                blend: {
                    color: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
                    alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
                }
            }] },
            primitive: { topology: 'triangle-list' },
        });

        this.#makeBindGroups();
    }


    #initBuffers() {
        const N = this.N;
        const particleStride = 4 * 4; // vec2 pos + vec2 vel (float32)
        const size = N * particleStride;


        //ping-pong storage buffers
        this.particlesA = this.device.createBuffer({ size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
        this.particlesB = this.device.createBuffer({ size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
        this.densities = this.device.createBuffer({ size: N * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });

        this.#initGridBuffers();

        //init positions in a block + add initial velocity
        const init = new Float32Array(N * 4);
        const spacing = Math.max(6, Math.floor(Math.min(this.simWidth, this.simHeight) / Math.sqrt(N)));
        const minX = spacing * 2;
        const minY = spacing * 2;
        const maxX = Math.max(minX, this.simWidth - spacing * 2);
        const maxY = Math.max(minY, this.simHeight - spacing * 2);
        const cols = Math.max(1, Math.floor((maxX - minX) / spacing) + 1);

        for (let idx = 0; idx < N; idx++) {
            const col = idx % cols;
            const row = Math.floor(idx / cols);

            const i = idx * 4;
            init[i + 0] = Math.min(maxX, minX + col * spacing) + (Math.random() - 0.5) * 2;
            init[i + 1] = Math.min(maxY, minY + row * spacing) + (Math.random() - 0.5) * 2;
            init[i + 2] = initial_velocity[0]; // vel.x
            init[i + 3] = initial_velocity[1]; // vel.y
        }

        this.device.queue.writeBuffer(this.particlesA, 0, init.buffer, init.byteOffset, init.byteLength);
    }

    #initGridBuffers() {
        this.cellCounts?.destroy();
        this.cellParticles?.destroy();

        const gridW = Math.max(1, Math.ceil(this.simWidth / this.params.h));
        const gridH = Math.max(1, Math.ceil(this.simHeight / this.params.h));

        this.params.gridWidth = gridW;
        this.params.gridHeight = gridH;

        this.gridCellCount = gridW * gridH;
        this.cellCounts = this.device.createBuffer({
            size: this.gridCellCount * 4,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
        });

        this.cellParticles = this.device.createBuffer({
            size: this.gridCellCount * this.params.maxCellParticles * 4,
            usage: GPUBufferUsage.STORAGE,
        });
    }

    #makeBindGroups() {
        const make = (inBuf, outBuf) => ({
            clearGrid: this.device.createBindGroup({
                layout: this.clearGridPipeline.getBindGroupLayout(0),
                entries: [
                    { binding: 0, resource: { buffer: this.cellCounts } },
                    { binding: 1, resource: { buffer: this.uniformBuf } },
                ],
            }),
            buildGrid: this.device.createBindGroup({
                layout: this.buildGridPipeline.getBindGroupLayout(0),
                entries: [
                    { binding: 0, resource: { buffer: inBuf } },
                    { binding: 1, resource: { buffer: this.cellCounts } },
                    { binding: 2, resource: { buffer: this.cellParticles } },
                    { binding: 3, resource: { buffer: this.uniformBuf } },
                ],
            }),
            density: this.device.createBindGroup({
                layout: this.densityPipeline.getBindGroupLayout(0),
                entries: [
                    { binding: 0, resource: { buffer: inBuf } },
                    { binding: 1, resource: { buffer: this.densities } },
                    { binding: 2, resource: { buffer: this.cellCounts } },
                    { binding: 3, resource: { buffer: this.cellParticles } },
                    { binding: 4, resource: { buffer: this.uniformBuf } },
                ],
            }),
            integrate: this.device.createBindGroup({
                layout: this.integratePipeline.getBindGroupLayout(0),
                entries: [
                    { binding: 0, resource: { buffer: inBuf } },
                    { binding: 1, resource: { buffer: outBuf } },
                    { binding: 2, resource: { buffer: this.densities } },
                    { binding: 3, resource: { buffer: this.cellCounts } },
                    { binding: 4, resource: { buffer: this.cellParticles } },
                    { binding: 5, resource: { buffer: this.uniformBuf } },
                ],
            }),
            render: this.device.createBindGroup({
                layout: this.renderPipeline.getBindGroupLayout(0),
                entries: [
                    { binding: 0, resource: { buffer: inBuf } },
                    { binding: 1, resource: { buffer: this.uniformBuf } },
                ],
            }),
        });


        this.bindA = make(this.particlesA, this.particlesB);
        this.bindB = make(this.particlesB, this.particlesA);
        this.toggle = false; // false -> A is current
    }

    resize(w, h) {
        this.simWidth = w; this.simHeight = h;
        this.params.bounds[0] = w; this.params.bounds[1] = h;

        this.#initGridBuffers();
        if (this.clearGridPipeline && this.buildGridPipeline) {
            this.#makeBindGroups();
        }
    }


    // -----------------------------------------------------------------------------
    // update and render
    // -----------------------------------------------------------------------------

    #updateUniforms(dt, pointer) {
        this.params.dt = dt;
        //map pointer to simulation pixels
        this.params.mousePos[0] = pointer.posN.x * this.simWidth;
        this.params.mousePos[1] = pointer.posN.y * this.simHeight;
        this.params.pointerDown = pointer.down ? 1 : 0;


        //pack into a simple Float32Array for upload (aligned to 16 bytes)
        const u = this.uniformData;
        u[0] = this.params.dt;
        u[1] = this.params.h;
        u[2] = this.params.mass;
        u[3] = this.params.restDensity;
        u[4] = this.params.pressure;
        u[5] = this.params.viscosity;
        u[6] = this.params.bounds[0];
        u[7] = this.params.bounds[1];
        u[8] = this.params.gravity[0];
        u[9] = this.params.gravity[1];
        u[10] = this.params.mousePos[0];
        u[11] = this.params.mousePos[1];
        u[12] = this.params.mouseRadius;
        u[13] = this.params.mouseStrength;
        u[14] = this.params.N;
        u[15] = this.params.pointerDown;
        u[16] = this.params.gridWidth;
        u[17] = this.params.gridHeight;
        u[18] = this.params.maxCellParticles;
        u[19] = 0;
        this.device.queue.writeBuffer(this.uniformBuf, 0, u.buffer, u.byteOffset, u.byteLength);
    }

    update(encoder, dt, pointer) {
        this.#updateUniforms(dt, pointer);

        const bind = this.toggle ? this.bindB : this.bindA;

        //clear grid counters
        {
            const pass = encoder.beginComputePass();
            pass.setPipeline(this.clearGridPipeline);
            pass.setBindGroup(0, bind.clearGrid);
            const wg = Math.ceil(this.gridCellCount / 128);
            pass.dispatchWorkgroups(wg);
            pass.end();
        }

        //build cell -> particle index table
        {
            const pass = encoder.beginComputePass();
            pass.setPipeline(this.buildGridPipeline);
            pass.setBindGroup(0, bind.buildGrid);
            const wg = Math.ceil(this.N / 128);
            pass.dispatchWorkgroups(wg);
            pass.end();
        }

        //density pass
        {
            const pass = encoder.beginComputePass();
            pass.setPipeline(this.densityPipeline);
            pass.setBindGroup(0, bind.density);
            const wg = Math.ceil(this.N / 128);
            pass.dispatchWorkgroups(wg);
            pass.end();
        }


        //integrate pass
        {
            const pass = encoder.beginComputePass();
            pass.setPipeline(this.integratePipeline);
            pass.setBindGroup(0, bind.integrate);
            const wg = Math.ceil(this.N / 128);
            pass.dispatchWorkgroups(wg);
            pass.end();
        }


        this.toggle = !this.toggle; // ping-pong
    }

    render(encoder, view) {
        const bind = this.toggle ? this.bindA : this.bindB; // after toggle, bind holds latest in buffer
        const pass = encoder.beginRenderPass({
            colorAttachments: [{ view, loadOp: 'clear', clearValue: { r: 0.05, g: 0.06, b: 0.08, a: 1 }, storeOp: 'store' }]
        });
        pass.setPipeline(this.renderPipeline);
        pass.setBindGroup(0, bind.render);

        pass.draw(6, this.N); //draw 2 triangles per particle (6 vertices), instanced by particle
        pass.end();
    }
}
