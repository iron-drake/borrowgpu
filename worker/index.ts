// The public relay of BorrowGPU, as a Cloudflare Worker. It only introduces a tab to the computer that has its code:
// messages of a few kilobytes, sealed (see python/borrowgpu/secure.py). The data goes directly from one to the other, or
// through a TURN server if there is no direct way. python/borrowgpu/relay.py does the same for a relay of your own, and
// passes on data as well.

import { DurableObject } from 'cloudflare:workers';

export interface Env {
  LOBBY: DurableObjectNamespace<Lobby>;
  /** The web sites whose page may use this relay, with a space in between. */
  PAGES: string;
  TABS_PER_VISITOR: number;
  ATTEMPTS_PER_MINUTE: number;
  /** For Cloudflare's TURN service. Without them, there are only direct connections. */
  TURN_KEY_ID?: string;
  TURN_KEY_TOKEN?: string;
  TURN_PER_VISITOR: number;
  TURN_PER_DAY: number;
}

const LETTERS = 'ABCDEFGHJKMNPQRSTUVWXYZ23456789'; // without those that look alike
const MINUTES = 10; // a code is valid
const MOST_TABS = 2000;
const LARGEST = 64 * 1024; // what one introduction may send in all. Enough for two descriptions of a connection
const TURN_SECONDS = 2 * 60 * 60;

const NO_WAY = 'no direct way between the two networks, and this relay only introduces; run your own: borrowgpu relay --tunnel';

type Side = { visitor: string; id: string };
type Tab = Side & { role: 'tab'; room?: string; roomEnds: number; key?: string; client?: string; asking?: string; passed: number };
type Client = Side & { role: 'client'; tab?: string };
type Refused = Side & { role: 'refused'; code: number; why: string };
type Who = Tab | Client | Refused;
type Message = { type?: string; place?: string; public?: string; sealed?: string; key?: string; reason?: string };

export default {
  async fetch(request, env): Promise<Response> {
    const { pathname } = new URL(request.url);
    const pages = env.PAGES.split(' ');
    if (pathname === '/') return Response.redirect(`${pages[0]}/borrowgpu/`, 302);
    const role = { '/tab': 'tab', '/client': 'client' }[pathname];
    if (!role) return new Response('not found\n', { status: 404 });
    if (request.headers.get('upgrade') !== 'websocket') return new Response('only for BorrowGPU\n', { status: 426 });
    const origin = request.headers.get('origin');
    // A tab is always a page of ours, and Python is never one
    if (role === 'tab' ? !pages.includes(origin ?? '') : origin) return new Response('only for the page of BorrowGPU\n', { status: 403 });
    return env.LOBBY.get(env.LOBBY.idFromName('lobby')).fetch(request);
  },
} satisfies ExportedHandler<Env>;

/** Everybody meets in one object. It sleeps in between, so what it has to know is stored with the connections. */
export class Lobby extends DurableObject<Env> {
  #attempts = new Map<string, number[]>();

  constructor(state: DurableObjectState, env: Env) {
    super(state, env);
    state.setWebSocketAutoResponse(new WebSocketRequestResponsePair('ping', 'pong'));
    state.storage.sql.exec('CREATE TABLE IF NOT EXISTS counts (day TEXT, what TEXT, n INTEGER, PRIMARY KEY (day, what))');
  }

  async fetch(request: Request): Promise<Response> {
    const role = new URL(request.url).pathname.slice(1) as 'tab' | 'client';
    const visitor = await this.#visitor(request.headers.get('cf-connecting-ip') ?? '');
    const pair = new WebSocketPair();
    const [outside, socket] = [pair[0], pair[1]];
    const id = crypto.randomUUID();
    this.ctx.acceptWebSocket(socket, [id]);
    if (role === 'tab') {
      const tabs = this.#all().filter(([, w]) => w.role === 'tab');
      if (tabs.length >= MOST_TABS) this.#refuse(socket, 4013, 'this relay is full');
      else if (tabs.filter(([, w]) => w.visitor === visitor).length >= this.env.TABS_PER_VISITOR) this.#refuse(socket, 4013, 'too many tabs from your address');
      else this.#newRoom(socket, { role, id, visitor, roomEnds: 0, passed: 0 });
    } else {
      if (this.#mayTry(visitor)) this.#save(socket, { role, id, visitor });
      else this.#refuse(socket, 4029, 'too many attempts, wait a minute');
    }
    return new Response(null, { status: 101, webSocket: outside });
  }

  async webSocketMessage(socket: WebSocket, data: string | ArrayBuffer): Promise<void> {
    const who = this.#who(socket);
    if (!who || who.role === 'refused') return;
    if (typeof data !== 'string') return this.#pass(socket, who, data);
    let message: Message;
    try {
      message = JSON.parse(data);
      if (typeof message !== 'object' || !message || data.length > LARGEST) throw new Error();
    } catch {
      return socket.close(4000, 'not understood');
    }
    await (who.role === 'tab' ? this.#fromTab(socket, who, message) : this.#fromClient(socket, who, message));
  }

  async webSocketClose(socket: WebSocket): Promise<void> {
    const who = this.#who(socket);
    try {
      socket.close(1000);
    } catch {
      // it was closed from here
    }
    if (who?.role === 'tab') {
      for (const id of [who.client, who.asking]) this.#find(id)?.close(4004, 'the tab was closed');
    } else if (who?.role === 'client' && who.tab) {
      const tab = this.#find(who.tab);
      const other = tab && (this.#who(tab) as Tab | undefined);
      if (!tab || !other) return;
      if (other.asking === who.id) {
        other.asking = undefined;
        say(tab, { type: 'gone' });
        if (!other.client && !other.key) return this.#newRoom(tab, other);
      }
      if (other.client === who.id) {
        other.client = undefined;
        say(tab, { type: 'disconnected' });
      }
      this.#save(tab, other);
    }
  }

  async webSocketError(socket: WebSocket): Promise<void> {
    await this.webSocketClose(socket);
  }

  // What the two sides say

  async #fromTab(socket: WebSocket, me: Tab, message: Message): Promise<void> {
    if (message.type === 'renew' && me.room) return this.#newRoom(socket, me);
    if (message.type === 'allow' && me.asking) {
      const client = this.#find(me.asking);
      if (me.client) this.#find(me.client)?.close(4009, 'connected from somewhere else');
      Object.assign(me, { client: me.asking, asking: undefined, key: short(message.key), passed: 0 });
      this.#save(socket, me);
      if (client) say(client, { type: 'welcome', public: short(message.public), key: me.key, passes: false });
      this.#count('allowed');
    } else if (message.type === 'refuse' && me.asking) {
      const asking = this.#find(me.asking);
      me.asking = undefined;
      if (!me.client && !me.key) this.#newRoom(socket, me);
      else this.#save(socket, me);
      asking?.close(4003, short(message.reason, 100) || 'refused on the page');
    } else if (message.type === 'end') {
      const others = [me.asking, me.client].map((id) => this.#find(id));
      Object.assign(me, { asking: undefined, client: undefined, key: undefined });
      this.#newRoom(socket, me);
      for (const other of others) other?.close(4003, 'ended on the page');
    }
  }

  async #fromClient(socket: WebSocket, me: Client, message: Message): Promise<void> {
    if (message.type === 'no direct way' && me.tab) {
      this.#count('no direct way');
      return socket.close(4020, NO_WAY);
    }
    const place = short(message.place);
    const found = place && this.#all().find(([, w]) => w.role === 'tab' && !w.asking && (w.key === place || (w.room === place && Date.now() < w.roomEnds)));
    if (!found) return socket.close(4001, place.length === 4 ? 'no tab has this code' : 'that tab is gone');
    const [tab, other] = found as [WebSocket, Tab];
    // Python needs the servers before it can describe its side of a direct connection
    if (message.type === 'servers') return say(socket, { type: 'servers', servers: await this.#servers(me.visitor) });
    if (me.tab) return socket.close(4000, 'not understood');
    me.tab = other.id;
    this.#save(socket, me);
    other.asking = me.id;
    if (place === other.room) other.room = undefined; // works once
    this.#save(tab, other);
    const servers = await this.#servers(other.visitor);
    say(tab, { type: 'asks', place, public: short(message.public), sealed: short(message.sealed, 20_000), servers });
  }

  /** Only the answer that describes the other side of the direct connection comes this way. */
  #pass(socket: WebSocket, who: Tab | Client, data: ArrayBuffer): void {
    const tabSocket = who.role === 'tab' ? socket : this.#find(who.tab);
    const tab = tabSocket && (this.#who(tabSocket) as Tab | undefined);
    if (!tabSocket || !tab || (who.role === 'client' && tab.client !== who.id)) return;
    const client = this.#find(tab.client);
    tab.passed += data.byteLength;
    this.#save(tabSocket, tab);
    if (tab.passed > LARGEST) {
      this.#count('no direct way');
      client?.close(4020, NO_WAY);
      return;
    }
    (who.role === 'tab' ? client : tabSocket)?.send(data);
  }

  // Limits

  /** Says why, and ends the connection a little later: it has to exist before the other side can hear that. */
  #refuse(socket: WebSocket, code: number, why: string): void {
    this.#save(socket, { role: 'refused', id: '', visitor: '', code, why });
    say(socket, { type: 'refused', reason: why });
    void this.ctx.storage.setAlarm(Date.now() + 200);
  }

  async alarm(): Promise<void> {
    for (const [socket, who] of this.#all()) if (who.role === 'refused') socket.close(who.code, who.why);
  }

  #mayTry(visitor: string): boolean {
    const now = Date.now();
    const recent = (this.#attempts.get(visitor) ?? []).filter((t) => t > now - 60_000);
    this.#attempts.set(visitor, [...recent, now]);
    if (this.#attempts.size > 10_000) this.#attempts.clear();
    return recent.length < this.env.ATTEMPTS_PER_MINUTE;
  }

  /** Access to Cloudflare's TURN servers for two hours, a few times per visitor and day. */
  async #servers(visitor: string): Promise<unknown[]> {
    const { TURN_KEY_ID: id, TURN_KEY_TOKEN: token } = this.env;
    if (!id || !token) return [];
    if (this.#today(`turn ${visitor}`) >= this.env.TURN_PER_VISITOR || this.#today('turn') >= this.env.TURN_PER_DAY) return [];
    this.#count(`turn ${visitor}`);
    this.#count('turn');
    const answer = await fetch(`https://rtc.live.cloudflare.com/v1/turn/keys/${id}/credentials/generate-ice-servers`, {
      method: 'POST',
      headers: { authorization: `Bearer ${token}`, 'content-type': 'application/json' },
      body: JSON.stringify({ ttl: TURN_SECONDS }),
    }).catch(() => undefined);
    if (!answer?.ok) return [];
    const { iceServers } = (await answer.json()) as { iceServers: { urls: string[]; username?: string }[] };
    return iceServers.filter((s) => s.username);
  }

  /** A visitor is a number that is another one every day. No address is stored. */
  async #visitor(address: string): Promise<string> {
    const day = today();
    let salt = await this.ctx.storage.get<{ day: string; value: string }>('salt');
    if (salt?.day !== day) {
      salt = { day, value: crypto.randomUUID() };
      await this.ctx.storage.put('salt', salt);
      this.ctx.storage.sql.exec("DELETE FROM counts WHERE what LIKE 'turn %'");
    }
    // One home has many addresses of version 6, which begin in the same way
    const home = address.includes(':') ? address.split(':').slice(0, 4).join(':') : address;
    const hash = await crypto.subtle.digest('SHA-256', new TextEncoder().encode(salt.value + home));
    return btoa(String.fromCharCode(...new Uint8Array(hash).slice(0, 12)));
  }

  #count(what: string): void {
    this.ctx.storage.sql.exec('INSERT INTO counts VALUES (?, ?, 1) ON CONFLICT DO UPDATE SET n = n + 1', today(), what);
  }

  #today(what: string): number {
    return (this.ctx.storage.sql.exec('SELECT n FROM counts WHERE day = ? AND what = ?', today(), what).toArray()[0]?.n as number) ?? 0;
  }

  // Who is there

  #newRoom(socket: WebSocket, me: Tab): void {
    const taken = new Set(this.#all().map(([, w]) => (w.role === 'tab' ? w.room : undefined)));
    do me.room = Array.from(crypto.getRandomValues(new Uint8Array(4)), (n) => LETTERS[n % LETTERS.length]).join('');
    while (taken.has(me.room));
    me.roomEnds = Date.now() + (MINUTES * 60 + 20) * 1000;
    this.#save(socket, me);
    say(socket, { type: 'room', room: me.room, minutes: MINUTES });
  }

  #all(): [WebSocket, Who][] {
    return this.ctx.getWebSockets().flatMap((s) => {
      const who = s.readyState === WebSocket.OPEN && this.#who(s);
      return who ? [[s, who] as [WebSocket, Who]] : [];
    });
  }
  #find = (id?: string) => (id ? this.ctx.getWebSockets(id).find((s) => s.readyState === WebSocket.OPEN) : undefined);
  #who = (socket: WebSocket) => socket.deserializeAttachment() as Who | undefined;
  #save = (socket: WebSocket, who: Who) => socket.serializeAttachment(who);
}

const today = () => new Date().toISOString().slice(0, 10);
const short = (text: unknown, most = 200) => (typeof text === 'string' ? text.slice(0, most) : '');
const say = (socket: WebSocket, message: object) => {
  try {
    socket.send(JSON.stringify(message));
  } catch {
    // it has just gone
  }
};
