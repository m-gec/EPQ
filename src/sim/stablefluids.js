import { createShaderModule, createSampler } from '../gpu/device.js';


// -----------------------------------------------------------------------------
// settings
// -----------------------------------------------------------------------------

const viscosity = 0.11;
const dissipation = 0.0;
const force_radius = 0.04; //relative to min(width,height)
const force_strength = 15.0; //velocity impulse scale
const dye_amount = 1.4; //how much dye to inject per tick when dragging

const grid_scale = 2; //simulation grid at half-resolution for beter performance

// -----------------------------------------------------------------------------



export class StableFluidsSim {

    // -----------------------------------------------------------------------------
    // initialise
    // -----------------------------------------------------------------------------

    constructor(device, context, format, canvas) {
        this.device = device; this.context = context; this.format = format; this.canvas = canvas;
        this.time = 0;

        this.gridScale = grid_scale;

        this.params = {
            dt: 1 / 120,
            viscosity: viscosity,
            dissipation: dissipation,
            forceRadius: force_radius,
            forceStrength: force_strength,
            dyeAmount: dye_amount,
        };

        this.uniformData = new Float32Array(16);

        this.ready = this.#init();
    }

    async #init() {
        this.sampler = createSampler(this.device);
        this.module = await createShaderModule(this.device, './src/gpu/shaders/stable/fluids.wgsl');
        this.blitModule = await createShaderModule(this.device, './src/gpu/shaders/stable/fullscreen.wgsl');

        this.#createPipelines();
        this.resize(this.canvas.width, this.canvas.height);
    }

    #createPipelines() {
        const m = this.module;
        this.pAdvectV = this.device.createComputePipeline({ layout: 'auto', compute: { module: m, entryPoint: 'advectVelocity' } });
        this.pAdvectD = this.device.createComputePipeline({ layout: 'auto', compute: { module: m, entryPoint: 'advectScalar' } });
        this.pDiverg  = this.device.createComputePipeline({ layout: 'auto', compute: { module: m, entryPoint: 'computeDivergence' } });
        this.pJacobi  = this.device.createComputePipeline({ layout: 'auto', compute: { module: m, entryPoint: 'jacobiPressure' } });
        this.pProject = this.device.createComputePipeline({ layout: 'auto', compute: { module: m, entryPoint: 'project' } });

        this.blitPipeline = this.device.createRenderPipeline({
            layout: 'auto',
            vertex:   { module: this.blitModule, entryPoint: 'vs' },
            fragment: { module: this.blitModule, entryPoint: 'fs', targets: [{ format: this.format }] },
            primitive: { topology: 'triangle-list' },
        });
    }

    #createTex(w, h, format = 'rgba16float') {
        return this.device.createTexture({
            size: { width: w, height: h },
            format,
            usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_SRC | GPUTextureUsage.COPY_DST,
        });
    }

    #destroyTextures() {
        this.velTexA?.destroy();
        this.velTexB?.destroy();
        this.dyeTexA?.destroy();
        this.dyeTexB?.destroy();
        this.prsTexA?.destroy();
        this.prsTexB?.destroy();
        this.divTex?.destroy();
    }

    resize(w, h) {
        this.width = Math.max(16, Math.floor(w / this.gridScale));
        this.height = Math.max(16, Math.floor(h / this.gridScale));

        this.#destroyTextures();

        //allocate ping-pong textures
        this.velTexA = this.#createTex(this.width, this.height, 'rgba16float');
        this.velTexB = this.#createTex(this.width, this.height, 'rgba16float');
        this.dyeTexA = this.#createTex(this.width, this.height, 'rgba16float');
        this.dyeTexB = this.#createTex(this.width, this.height, 'rgba16float');
        this.prsTexA = this.#createTex(this.width, this.height, 'rgba16float');
        this.prsTexB = this.#createTex(this.width, this.height, 'rgba16float');
        this.divTex  = this.#createTex(this.width, this.height, 'rgba16float');

        //uniform buffer: 16 floats * 4 bytes
        this.uniformBuf?.destroy();
        this.uniformBuf = this.device.createBuffer({ size: 16 * 4, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });

        //preinitialise sampled views
        this.velViewA = this.velTexA.createView();
        this.velViewB = this.velTexB.createView();
        this.dyeViewA = this.dyeTexA.createView();
        this.dyeViewB = this.dyeTexB.createView();
        this.prsViewA = this.prsTexA.createView();
        this.prsViewB = this.prsTexB.createView();
        this.divView  = this.divTex.createView();

        //storage views
        this.velStoreA = this.velTexA.createView();
        this.velStoreB = this.velTexB.createView();
        this.dyeStoreA = this.dyeTexA.createView();
        this.dyeStoreB = this.dyeTexB.createView();
        this.prsStoreA = this.prsTexA.createView();
        this.prsStoreB = this.prsTexB.createView();
        this.divStore  = this.divTex.createView();

        this.#makeBindGroups();
    }

    #makeBindGroups() {
        const sampler = this.sampler;
        const ubuf = this.uniformBuf;

        const makeAdvectV = (srcVel, dstVel) => this.device.createBindGroup({
            layout: this.pAdvectV.getBindGroupLayout(0),
            entries: [
                { binding: 0, resource: sampler },
                { binding: 1, resource: srcVel }, //sample velocity
                { binding: 2, resource: dstVel }, //write velocity
                { binding: 3, resource: { buffer: ubuf } },
            ],
        });

        const makeAdvectD = (srcVel, srcDye, dstDye) => this.device.createBindGroup({
            layout: this.pAdvectD.getBindGroupLayout(0),
            entries: [
                { binding: 0, resource: sampler },
                { binding: 1, resource: srcVel }, // sample latest velocity
                { binding: 2, resource: srcDye },
                { binding: 3, resource: { buffer: ubuf } },
                { binding: 4, resource: dstDye },
            ],
        });

        const makeDivergence = (srcVel) => this.device.createBindGroup({
            layout: this.pDiverg.getBindGroupLayout(0),
            entries: [
                { binding: 1, resource: srcVel },
                { binding: 2, resource: this.divStore },
                { binding: 3, resource: { buffer: ubuf } },
            ],
        });

        const makeJacobi = (srcPrs, dstPrs) => this.device.createBindGroup({
            layout: this.pJacobi.getBindGroupLayout(0),
            entries: [
                { binding: 1, resource: this.divView },
                { binding: 2, resource: srcPrs },
                { binding: 3, resource: { buffer: ubuf } },
                { binding: 4, resource: dstPrs },
            ],
        });

        const makeProject = (srcVel, srcPrs, dstVel) => this.device.createBindGroup({
            layout: this.pProject.getBindGroupLayout(0),
            entries: [
                { binding: 1, resource: srcVel },
                { binding: 2, resource: srcPrs },
                { binding: 3, resource: { buffer: ubuf } },
                { binding: 4, resource: dstVel },
            ],
        });

        //build all needed bind groups for ping-ponging
        this.bg = {
            advV_AtoB: makeAdvectV(this.velViewA, this.velStoreB),
            advV_BtoA: makeAdvectV(this.velViewB, this.velStoreA),

            //dye is always advected by the current velocity (A after projection)
            advD_AtoB: makeAdvectD(this.velViewA, this.dyeViewA, this.dyeStoreB),
            advD_BtoA: makeAdvectD(this.velViewA, this.dyeViewB, this.dyeStoreA),

            div_fromA: makeDivergence(this.velViewA),
            div_fromB: makeDivergence(this.velViewB),

            jac_AtoB: makeJacobi(this.prsViewA, this.prsStoreB),
            jac_BtoA: makeJacobi(this.prsViewB, this.prsStoreA),

            //projection: all combinations to select the latest pressure each frame
            proj_VA_PA_toB: makeProject(this.velViewA, this.prsViewA, this.velStoreB),
            proj_VA_PB_toB: makeProject(this.velViewA, this.prsViewB, this.velStoreB),
            proj_VB_PA_toA: makeProject(this.velViewB, this.prsViewA, this.velStoreA),
            proj_VB_PB_toA: makeProject(this.velViewB, this.prsViewB, this.velStoreA),
        };

        //blit (draw) density to screen
        const blitLayout = this.blitPipeline.getBindGroupLayout(0);
        this.blitBGA = this.device.createBindGroup({
            layout: blitLayout,
            entries: [
                { binding: 0, resource: this.sampler },
                { binding: 1, resource: this.dyeViewA },
            ]
        });
        this.blitBGB = this.device.createBindGroup({
            layout: blitLayout,
            entries: [
                { binding: 0, resource: this.sampler },
                { binding: 1, resource: this.dyeViewB },
            ]
        });

        this.toggleV = false; // false => A is current velocity
        this.toggleD = false; // false => A is current dye
        this.toggleP = false; // false => A is current pressure
    }


    // -----------------------------------------------------------------------------
    // upload and update data
    // -----------------------------------------------------------------------------

    #uploadUniforms(dt, pointer) {
        const minDim = Math.min(this.width, this.height);
        const forceRadiusPx = this.params.forceRadius * minDim; // in grid cells

        const data = this.uniformData;
        data[0] = this.width;
        data[1] = this.height;
        data[2] = this.canvas.width;
        data[3] = this.canvas.height;
        data[4] = dt;
        data[5] = this.params.dissipation;
        data[6] = this.params.viscosity;
        data[7] = this.time;
        data[8] = pointer.posN.x;
        data[9] = pointer.posN.y;
        data[10] = forceRadiusPx;
        data[11] = this.params.forceStrength;
        data[12] = this.params.dyeAmount;
        data[13] = pointer.down ? 1 : 0;
        data[14] = pointer.deltaN.x * this.width;
        data[15] = -pointer.deltaN.y * this.height;
        this.device.queue.writeBuffer(this.uniformBuf, 0, data.buffer, data.byteOffset, data.byteLength);
    }

    update(encoder, dt, pointer) { //runs the compute shaders in parallel
        this.time += dt;
        this.#uploadUniforms(dt, pointer);

        const wgX = Math.ceil(this.width / 16);
        const wgY = Math.ceil(this.height / 16);

        // 1) advect velocity (ping-pong)
        {
            const pass = encoder.beginComputePass();
            pass.setPipeline(this.pAdvectV);
            pass.setBindGroup(0, this.toggleV ? this.bg.advV_BtoA : this.bg.advV_AtoB);
            pass.dispatchWorkgroups(wgX, wgY);
            pass.end();
            this.toggleV = !this.toggleV;
        }

        // 2) compute divergence from the current velocity (A if toggleV==false, else B)
        {
            const pass = encoder.beginComputePass();
            pass.setPipeline(this.pDiverg);
            pass.setBindGroup(0, this.toggleV ? this.bg.div_fromB : this.bg.div_fromA);
            pass.dispatchWorkgroups(wgX, wgY);
            pass.end();
        }

        // 3) pressure solve (Jacobi iterations)
        for (let i = 0; i < 20; i++) {
            const pass = encoder.beginComputePass();
            pass.setPipeline(this.pJacobi);
            pass.setBindGroup(0, this.toggleP ? this.bg.jac_BtoA : this.bg.jac_AtoB);
            pass.dispatchWorkgroups(wgX, wgY);
            pass.end();
            this.toggleP = !this.toggleP;
        }

        // 4) projection: subtract grad(p) using the latest pressure from the Jacobi loop
        {
            // After the loop, the texture with the latest pressure is (!this.toggleP): true --> A, false --> B
            const prsIsA = !this.toggleP;
            const pass = encoder.beginComputePass();
            pass.setPipeline(this.pProject);

            let bg;
            if (this.toggleV) { // current velocity is in B --> write to A
                bg = prsIsA ? this.bg.proj_VB_PA_toA : this.bg.proj_VB_PB_toA;
            } else {            // current velocity is in A --> write to B
                bg = prsIsA ? this.bg.proj_VA_PA_toB : this.bg.proj_VA_PB_toB;
            }
            pass.setBindGroup(0, bg);
            pass.dispatchWorkgroups(wgX, wgY);
            pass.end();

            // Keep your convention that velocity ends up in A after projection each frame
            this.toggleV = false;
        }

        // 5) Advect dye by current velocity A (+ inject dye inside shader)
        {
            const pass = encoder.beginComputePass();
            pass.setPipeline(this.pAdvectD);
            pass.setBindGroup(0, this.toggleD ? this.bg.advD_BtoA : this.bg.advD_AtoB);
            pass.dispatchWorkgroups(wgX, wgY);
            pass.end();
            this.toggleD = !this.toggleD;
        }
    }


    // -----------------------------------------------------------------------------
    // render
    // -----------------------------------------------------------------------------

    render(encoder, view) {
        const blitBG = this.toggleD ? this.blitBGB : this.blitBGA;

        const pass = encoder.beginRenderPass({
            colorAttachments: [{ view, loadOp: 'clear', clearValue: { r: 0.05, g: 0.06, b: 0.08, a: 1 }, storeOp: 'store' }]
        });
        pass.setPipeline(this.blitPipeline);
        pass.setBindGroup(0, blitBG);
        pass.draw(3, 1, 0, 0); // fullscreen triangle
        pass.end();
    }
}
