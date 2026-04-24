
export class Pointer { //pointers support both mouse & touch
    constructor(canvas) {
        this.canvas = canvas;
        this.down = false;
        this.posN = { x: 0.5, y: 0.5 }; // normalized 0 to 1
        this.deltaN = { x: 0, y: 0 };

        canvas.addEventListener('pointerdown', this.#onDown, { passive: true });
        window.addEventListener('pointermove', this.#onMove, { passive: true });
        window.addEventListener('pointerup', this.#onUp, { passive: true });
        window.addEventListener('pointercancel', this.#onUp, { passive: true });
    }

    
    /* events */

    #onDown = (e) => {
        this.down = true;
        this.#updatePos(e);
    };

    #onMove = (e) => {
        if (!this.down && e.buttons === 0) return; //ignore hover move spam
        const prev = { ...this.posN };
        this.#updatePos(e);
        this.deltaN.x = this.posN.x - prev.x;
        this.deltaN.y = this.posN.y - prev.y;
    };

    #onUp = () => {
        this.down = false;
        this.deltaN.x = this.deltaN.y = 0;
    };


    /* update */

    #updatePos(e) {
        const rect = this.canvas.getBoundingClientRect();
        const x = (e.clientX - rect.left) / rect.width;
        const y = (e.clientY - rect.top) / rect.height;
        
        //clamp 0 to 1
        this.posN.x = Math.max(0, Math.min(1, x));
        this.posN.y = Math.max(0, Math.min(1, y));
    }
}