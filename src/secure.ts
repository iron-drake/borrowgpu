// Encryption between the tab and Python. The explanation is in python/borrowgpu/secure.py, the other half of this.

type Bytes = Uint8Array<ArrayBuffer>;
const { subtle } = crypto;
const text = new TextEncoder();
const LETTERS = 'ABCDEFGHJKMNPQRSTUVWXYZ23456789'; // without those that look alike
const CURVE = { name: 'ECDH', namedCurve: 'P-256' } as const;

/** The part of the code that the relay does not get. */
export function newSecret(length = 12): string {
  let secret = '';
  while (secret.length < length) {
    const [n] = crypto.getRandomValues(new Uint8Array(1));
    if (n! < 256 - (256 % LETTERS.length)) secret += LETTERS[n! % LETTERS.length];
  }
  return secret;
}
export const asBytes = (letters: string) => text.encode(letters) as Bytes;

const join = (...parts: Bytes[]) => {
  const all = new Uint8Array(parts.reduce((n, p) => n + p.length, 0));
  let at = 0;
  for (const part of parts) {
    all.set(part, at);
    at += part.length;
  }
  return all;
};
const decode = (base64: string) => Uint8Array.from(atob(base64), (c) => c.charCodeAt(0));
export const encode = (data: Bytes) => btoa(String.fromCharCode(...data));

async function derive(secret: Bytes, salt: Bytes, purpose: string, length: number): Promise<Bytes> {
  const key = await subtle.importKey('raw', secret, 'HKDF', false, ['deriveBits']);
  return new Uint8Array(await subtle.deriveBits({ name: 'HKDF', hash: 'SHA-256', salt, info: text.encode(`borrowgpu ${purpose}`) }, key, length * 8));
}
const aes = (key: Bytes) => subtle.importKey('raw', key, 'AES-GCM', false, ['encrypt', 'decrypt']);

export type Hello = { place: string; public: string; sealed: string };

/** `offer`: for a direct connection with WebRTC. */
export type Asker = { name: string; offer?: string; confirms: boolean };

/** Who asks. Fails if they do not know the secret. */
export async function openHello(hello: Hello, secret: Bytes): Promise<Asker> {
  const sealed = decode(hello.sealed);
  const key = await aes(await derive(secret, asBytes(hello.place), 'hello', 32));
  const opened = await subtle.decrypt({ name: 'AES-GCM', iv: sealed.slice(0, 12), additionalData: decode(hello.public) }, key, sealed.slice(12));
  const { name, offer, confirms } = JSON.parse(new TextDecoder().decode(opened));
  return { name: String(name).slice(0, 60), offer: typeof offer === 'string' ? offer : undefined, confirms: confirms === true };
}

/** Answers a hello. `next` is the secret for a later connection. */
export async function accept(hello: Hello, secret: Bytes): Promise<{ public: string; cipher: Cipher; next: Bytes }> {
  const own = await subtle.generateKey(CURVE, false, ['deriveBits']);
  const mine = new Uint8Array(await subtle.exportKey('raw', own.publicKey));
  const theirs = decode(hello.public);
  const shared = await subtle.deriveBits({ name: 'ECDH', public: await subtle.importKey('raw', theirs, CURVE, false, []) }, own.privateKey, 256);
  const salt = new Uint8Array(await subtle.digest('SHA-256', join(theirs, mine)));
  const keys = await derive(join(new Uint8Array(shared), secret), salt, 'session', 96);
  const cipher = new Cipher(await aes(keys.slice(32, 64)), await aes(keys.slice(0, 32)));
  return { public: encode(mine), cipher, next: keys.slice(64) };
}

/** Every frame has the next number. Calls have to wait for the one before. */
export class Cipher {
  #sent = 0;
  #received = 0;
  readonly #sending: CryptoKey;
  readonly #receiving: CryptoKey;
  constructor(sending: CryptoKey, receiving: CryptoKey) {
    this.#sending = sending;
    this.#receiving = receiving;
  }

  async seal(frame: Bytes): Promise<Bytes> {
    const sealed = await subtle.encrypt({ name: 'AES-GCM', iv: number(this.#sent++), additionalData: frame.slice(0, 1) }, this.#sending, frame.subarray(1));
    return join(frame.slice(0, 1), new Uint8Array(sealed));
  }

  async open(frame: Bytes): Promise<Bytes> {
    const opened = await subtle.decrypt({ name: 'AES-GCM', iv: number(this.#received++), additionalData: frame.slice(0, 1) }, this.#receiving, frame.subarray(1));
    return join(frame.slice(0, 1), new Uint8Array(opened));
  }
}

const number = (n: number) => {
  const iv = new Uint8Array(12);
  new DataView(iv.buffer).setBigUint64(4, BigInt(n));
  return iv;
};
