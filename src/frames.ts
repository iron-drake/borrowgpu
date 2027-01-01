// A message can be large, so it travels in pieces. The first byte of a piece says whether it is the last one.
// To the tab, only a few pieces are on their way at a time: it confirms each with a frame that is just a 2. So
// nothing else has to wait long behind a large message, such as the question of the relay whether the tab is still there.

const PIECE = 2 ** 17; // WebRTC takes 2 ** 18 at most
export const CONFIRMATION = Uint8Array.of(2);

export function* toFrames(message: Uint8Array): Generator<Uint8Array<ArrayBuffer>> {
  for (let at = 0; at < message.length; at += PIECE) {
    const piece = message.subarray(at, at + PIECE);
    const frame = new Uint8Array(piece.length + 1);
    frame[0] = at + PIECE >= message.length ? 1 : 0;
    frame.set(piece, 1);
    yield frame;
  }
}

export class Collector {
  #pieces: Uint8Array[] = [];
  #size = 0;
  readonly #limit: number;
  constructor(limit: number) {
    this.#limit = limit;
  }

  /** Returns the message with its last piece. */
  add(frame: Uint8Array): Uint8Array<ArrayBuffer> | undefined {
    this.#size += frame.length - 1;
    if (this.#size > this.#limit) throw new Error('A message is too large.');
    this.#pieces.push(frame.subarray(1));
    if (!frame[0]) return undefined;
    const message = new Uint8Array(this.#size);
    let at = 0;
    for (const piece of this.#pieces) {
      message.set(piece, at);
      at += piece.length;
    }
    this.#pieces = [];
    this.#size = 0;
    return message;
  }
}
