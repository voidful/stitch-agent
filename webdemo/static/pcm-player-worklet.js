class StitchPcmJitterPlayer extends AudioWorkletProcessor {
  constructor(options) {
    super();
    const prebufferMs = options.processorOptions?.prebufferMs ?? 80;
    const startupDelayMs = options.processorOptions?.startupDelayMs ?? 240;
    this.prebufferFrames = Math.max(128, Math.round(sampleRate * prebufferMs / 1000));
    this.startupDelayFrames = Math.max(
      0,
      Math.round(sampleRate * startupDelayMs / 1000),
    );
    this.startupFramesRemaining = 0;
    this.queue = [];
    this.offset = 0;
    this.bufferedFrames = 0;
    this.playing = false;
    this.lastRequestId = null;
    this.lastSequence = 0;

    this.port.onmessage = (event) => {
      const message = event.data || {};
      if (message.type === "reset") {
        this.reset();
        return;
      }
      if (message.type !== "push" || !(message.samples instanceof Float32Array)) return;
      if (!message.samples.length) return;
      this.queue.push(message.samples);
      this.bufferedFrames += message.samples.length;
      this.lastRequestId = message.requestId || null;
      this.lastSequence = Number(message.sequence) || 0;
      if (!this.playing && this.bufferedFrames >= this.prebufferFrames) {
        this.playing = true;
        this.startupFramesRemaining = this.startupDelayFrames;
      }
    };
  }

  reset() {
    this.queue.length = 0;
    this.offset = 0;
    this.bufferedFrames = 0;
    this.playing = false;
    this.startupFramesRemaining = 0;
    this.lastRequestId = null;
    this.lastSequence = 0;
  }

  process(_inputs, outputs) {
    const output = outputs[0]?.[0];
    if (!output) return true;
    output.fill(0);
    if (!this.playing) return true;

    let writeOffset = 0;
    if (this.startupFramesRemaining > 0) {
      const waitFrames = Math.min(output.length, this.startupFramesRemaining);
      this.startupFramesRemaining -= waitFrames;
      writeOffset += waitFrames;
      if (this.startupFramesRemaining === 0) {
        this.port.postMessage({
          type: "started",
          requestId: this.lastRequestId,
          sequence: this.lastSequence,
          bufferedFrames: this.bufferedFrames,
        });
      }
    }
    while (writeOffset < output.length && this.queue.length) {
      const chunk = this.queue[0];
      const available = chunk.length - this.offset;
      const copyCount = Math.min(available, output.length - writeOffset);
      output.set(
        chunk.subarray(this.offset, this.offset + copyCount),
        writeOffset,
      );
      this.offset += copyCount;
      writeOffset += copyCount;
      this.bufferedFrames -= copyCount;
      if (this.offset === chunk.length) {
        this.queue.shift();
        this.offset = 0;
      }
    }

    if (!this.queue.length) {
      const requestId = this.lastRequestId;
      const sequence = this.lastSequence;
      this.playing = false;
      this.bufferedFrames = 0;
      this.port.postMessage({ type: "drain", requestId, sequence });
    }
    return true;
  }
}

registerProcessor("stitch-pcm-jitter-player", StitchPcmJitterPlayer);
