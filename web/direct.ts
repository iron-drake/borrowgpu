import type { Order } from './worker.ts';

type Bytes = Uint8Array<ArrayBuffer>;
const STUN = ['stun:stun.cloudflare.com:3478', 'stun:stun.l.google.com:19302']; // they tell a computer its public address
const GATHERING = 2500; // milliseconds
const MOST_WAITING = 2 ** 21;

/** The page's end of a direct connection with WebRTC. It only carries sealed frames between the line and the worker. */
export class DirectLine {
  #peer?: RTCPeerConnection;
  #channel?: RTCDataChannel;
  #unsent: Bytes[] = [];
  readonly #order: (o: Order, transfer?: Transferable[]) => void;
  constructor(order: (o: Order, transfer?: Transferable[]) => void) {
    this.#order = order;
  }

  /** `servers`: TURN servers, which pass data on if there is no direct way. */
  async answer(sdp: string, servers: RTCIceServer[]): Promise<void> {
    this.close();
    try {
      const peer = (this.#peer = new RTCPeerConnection({ iceServers: [{ urls: STUN }, ...servers] }));
      peer.ondatachannel = ({ channel }) => {
        channel.binaryType = 'arraybuffer';
        channel.bufferedAmountLowThreshold = MOST_WAITING / 2;
        channel.onbufferedamountlow = () => this.#flush();
        channel.onmessage = ({ data }: MessageEvent<ArrayBuffer>) => this.#order({ type: 'frame', frame: new Uint8Array(data) }, [data]);
        this.#channel = channel;
      };
      await peer.setRemoteDescription({ type: 'offer', sdp });
      await peer.setLocalDescription(await peer.createAnswer());
      await new Promise<void>((resolve) => {
        const look = () => peer.iceGatheringState === 'complete' && resolve();
        peer.onicegatheringstatechange = look;
        setTimeout(resolve, GATHERING);
        look();
      });
      this.#order({ type: 'answer', sdp: peer.localDescription!.sdp });
    } catch {
      this.close();
      this.#order({ type: 'answer' }); // the relay can do it
    }
  }

  send(frame: Bytes): void {
    this.#unsent.push(frame);
    this.#flush();
  }

  #flush(): void {
    const channel = this.#channel;
    while (this.#unsent.length && channel?.readyState === 'open' && channel.bufferedAmount < MOST_WAITING) {
      const frame = this.#unsent.shift()!;
      channel.send(frame);
      this.#order({ type: 'sent', bytes: frame.length });
    }
  }

  close(): void {
    this.#unsent = [];
    this.#channel = undefined;
    this.#peer?.close();
    this.#peer = undefined;
  }
}
