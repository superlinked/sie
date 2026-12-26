/**
 * Replies that never end, are cut, are empty or are not in the wanted format,
 * and WebSocket connections that fail. A local server sends them, so `fetch`
 * and `WebSocket` fail as they do in use.
 */

import { createHash } from "node:crypto";
import { type Server, type ServerResponse, createServer } from "node:http";
import { type AddressInfo, type Socket, createServer as createTcpServer } from "node:net";
import type { Duplex } from "node:stream";
import { setFlagsFromString } from "node:v8";
import { runInNewContext } from "node:vm";
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import { SIEClient } from "../src/client.js";
import { RequestError, SIEConnectionError, SIEError, ServerError } from "../src/errors.js";
import { packMessage } from "../src/msgpack.js";

type Fault = "hang" | "hangError" | "cut" | "cutStream" | "empty" | "html" | "null" | "cutOnce";

const requests = new Map<string, number>();
let server: Server;
let origin = "";
let counter = 0;

const CHAT_REPLY = {
  id: "c",
  object: "chat.completion",
  model: "m",
  choices: [{ index: 0, message: { role: "assistant", content: "ok" }, finish_reason: "stop" }],
};

function goodReply(path: string): { type: string; body: Uint8Array | string } {
  const msgpack = (value: unknown) => ({ type: "application/msgpack", body: packMessage(value) });
  if (path.startsWith("/v1/encode")) {
    return msgpack({ items: [{ dense: { values: new Float32Array([1]) } }] });
  }
  if (path.startsWith("/v1/score")) {
    return msgpack({ model: "m", scores: [{ item_id: "item-0", score: 1, rank: 0 }] });
  }
  if (path.startsWith("/v1/extract")) return msgpack({ items: [{ entities: [] }] });
  return { type: "application/json", body: JSON.stringify(CHAT_REPLY) };
}

function answer(fault: Fault, attempt: number, path: string, response: ServerResponse): void {
  const json = { "Content-Type": "application/json" };
  if (fault === "hang" || fault === "hangError") {
    response.writeHead(fault === "hang" ? 200 : 500, json);
    response.write("{");
    return;
  }
  if (fault === "cutStream") {
    response.writeHead(200, { "Content-Type": "text/event-stream" });
    const chunk = path === "/v1/chat/completions" ? { choices: [] } : { text_delta: "a" };
    response.write(`data: ${JSON.stringify(chunk)}\n\n`, () => response.destroy());
    return;
  }
  if (fault === "cut" || (fault === "cutOnce" && attempt === 1)) {
    response.writeHead(200, { ...json, "Content-Length": "1000" });
    response.write("{", () => response.destroy());
    return;
  }
  if (fault === "cutOnce") {
    const { type, body } = goodReply(path);
    response.writeHead(200, { "Content-Type": type });
    response.end(body);
    return;
  }
  const bodies = { empty: "", html: "<html>maintenance</html>", null: "null" };
  response.writeHead(200, fault === "html" ? { "Content-Type": "text/html" } : json);
  response.end(bodies[fault]);
}

/** Answers a WebSocket upgrade: `/ws-hang`, `/ws-refuse`, `/ws-text/<text>`. */
function upgrade(url: string, key: string, socket: Duplex): void {
  const [, mode, text = ""] = url.split("/");
  if (mode === "ws-hang") return;
  if (mode === "ws-refuse") {
    socket.end("HTTP/1.1 401 Unauthorized\r\nContent-Length: 0\r\n\r\n");
    return;
  }
  const accept = createHash("sha1")
    .update(`${key}258EAFA5-E914-47DA-95CA-C5AB0DC85B11`)
    .digest("base64");
  const payload = Buffer.from(decodeURIComponent(text));
  socket.write(
    `HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: ${accept}\r\n\r\n`,
  );
  socket.write(Buffer.concat([Buffer.from([0x81, payload.length]), payload]));
  if (mode === "ws-close") socket.end(Buffer.from([0x88, 0]));
  if (mode === "ws-cut") socket.end();
  if (mode === "ws-close-reset") {
    socket.write(Buffer.from([0x88, 2, 0x03, 0xe8]), () => (socket as Socket).resetAndDestroy());
  }
}

const upgradeAuthorization: (string | undefined)[] = [];
const upgradedSockets: Duplex[] = [];

beforeAll(async () => {
  server = createServer((request, response) => {
    const [, fault, id, ...rest] = (request.url ?? "").split("/");
    request.resume();
    request.on("end", () => {
      const attempt = (requests.get(id ?? "") ?? 0) + 1;
      requests.set(id ?? "", attempt);
      answer(fault as Fault, attempt, `/${rest.join("/")}`, response);
    });
  });
  server.on("upgrade", (request, socket) => {
    socket.on("error", () => {});
    upgradedSockets.push(socket);
    upgradeAuthorization.push(request.headers.authorization);
    upgrade(request.url ?? "", String(request.headers["sec-websocket-key"]), socket);
  });
  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
  origin = `http://127.0.0.1:${(server.address() as AddressInfo).port}`;
});

afterAll(async () => {
  for (const socket of upgradedSockets) socket.destroy();
  server.closeAllConnections();
  await new Promise((resolve) => server.close(resolve));
});

const CALLS: Record<string, (client: SIEClient) => Promise<unknown>> = {
  encode: (client) => client.encode("m", { text: "x" }),
  score: (client) => client.score("m", { text: "q" }, [{ text: "x" }]),
  extract: (client) => client.extract("m", { text: "x" }, { labels: ["a"] }),
  decisions: (client) => client.decisions({ model: "m", input: "x" }),
  generate: (client) => client.generate("m", "x", { maxNewTokens: 1 }),
  chatCompletions: (client) => client.chatCompletions({ model: "m", messages: [] }),
  responses: (client) => client.responses({ model: "m", input: "x" }),
  listModels: (client) => client.listModels(),
  getModel: (client) => client.getModel("m"),
  getCapacity: (client) => client.getCapacity(),
  getPool: (client) => client.getPool("p"),
  createPool: (client) => client.createPool("p", { l4: 1 }),
  estimate: (client) => client.estimate("/v1/encode/m", {}),
  recommend: (client) => client.recommend("rerank"),
  "files.upload": (client) => client.files.upload("{}"),
  "jobs.get": (client) => client.jobs.get("j"),
};

async function failure(
  name: string,
  fault: Fault,
): Promise<{ error: unknown; sent: number | undefined }> {
  counter += 1;
  const id = String(counter);
  const client = new SIEClient(`${origin}/${fault}/${id}`, {
    timeoutMs: fault.startsWith("hang") ? 100 : 5_000,
    waitForCapacity: false,
  });
  const error = await CALLS[name]?.(client).then(
    () => undefined,
    (caught: unknown) => caught,
  );
  await client.close();
  return { error, sent: requests.get(id) };
}

/** Calls whose success does not depend on the body of the reply. */
const BODYLESS = new Set(["createPool"]);
/** Calls for which an empty 200 is an accepted reply, as in the Python SDK. */
const EMPTY_ACCEPTED = new Set(["jobs.get", ...BODYLESS]);
/** Calls that pass a JSON body on as it is. */
const SHAPE_UNCHECKED = new Set(["jobs.get", ...BODYLESS]);
const names = Object.keys(CALLS);
const UPLOAD_FLOOR = new Set(["files.upload"]);

describe("a reply body that does not end", () => {
  it.each(names.filter((name) => !UPLOAD_FLOOR.has(name)))(
    "%s ends at the timeout",
    async (name) => {
      for (const fault of ["hang", "hangError"] as const) {
        const { error } = await failure(name, fault);
        expect(error).toBeInstanceOf(SIEError);
      }
    },
  );

  it("ends at the timeout after a garbage collection", async () => {
    setFlagsFromString("--expose-gc");
    const collectGarbage = runInNewContext("gc") as () => void;
    const collecting = setInterval(collectGarbage, 20);
    try {
      const { error } = await failure("listModels", "hang");
      expect(error).toMatchObject({ name: "SIEConnectionError", kind: "timeout" });
    } finally {
      clearInterval(collecting);
    }
  });

  it("is a timeout, not a connection to try again", async () => {
    const { error, sent } = await failure("encode", "hang");
    expect(error).toMatchObject({ name: "SIEConnectionError", kind: "timeout" });
    expect(sent).toBe(1);
  });
});

describe("a reply body that cannot be used", () => {
  it.each(names)("%s reports a cut body as a connection error", async (name) => {
    const { error, sent } = await failure(name, "cut");
    expect(error).toBeInstanceOf(SIEConnectionError);
    expect(sent).toBe(1);
  });

  it.each(names.filter((name) => !BODYLESS.has(name)))(
    "%s reports a body in another format without quoting it",
    async (name) => {
      const { error } = await failure(name, "html");
      expect(error).toBeInstanceOf(RequestError);
      expect((error as RequestError).statusCode).toBe(200);
      expect((error as RequestError).message).not.toContain("maintenance");
    },
  );

  it.each(names.filter((name) => !EMPTY_ACCEPTED.has(name)))(
    "%s reports an empty body",
    async (name) => {
      expect((await failure(name, "empty")).error).toBeInstanceOf(RequestError);
    },
  );

  it.each(names.filter((name) => !SHAPE_UNCHECKED.has(name)))(
    "%s reports a body of another shape",
    async (name) => {
      expect((await failure(name, "null")).error).toBeInstanceOf(RequestError);
    },
  );
});

describe("a status line that `new Response` refuses", () => {
  it.each([
    ["401 \u672a\u6388\u6743", RequestError, 401],
    ["600 Odd", ServerError, 600],
  ])("%s keeps its status and is sent once", async (statusLine, type, status) => {
    let sent = 0;
    const odd = createTcpServer((socket) => {
      socket.on("error", () => {});
      socket.once("data", () => {
        sent += 1;
        const body = '{"error":{"code":"BAD","message":"bad key"}}';
        socket.end(
          `HTTP/1.1 ${statusLine}\r\nContent-Type: application/json\r\nContent-Length: ${body.length}\r\nConnection: close\r\n\r\n${body}`,
        );
      });
    });
    await new Promise<void>((resolve) => odd.listen(0, "127.0.0.1", resolve));
    try {
      const client = new SIEClient(`http://127.0.0.1:${(odd.address() as AddressInfo).port}`);
      const error = await client.encode("m", { text: "x" }).catch((caught: unknown) => caught);
      expect(error).toBeInstanceOf(type);
      expect(error).toMatchObject({ statusCode: status });
      expect((error as SIEError).message).toContain("bad key");
      expect(sent).toBe(1);
    } finally {
      odd.close();
    }
  });
});

describe("a cut body under waitForCapacity", () => {
  it.each([
    ["encode", 2],
    ["score", 2],
    ["extract", 2],
    ["generate", 1],
    ["chatCompletions", 1],
    ["responses", 1],
  ])("%s sends %i request(s)", { timeout: 10_000 }, async (name, sent) => {
    counter += 1;
    const id = String(counter);
    const client = new SIEClient(`${origin}/cutOnce/${id}`, {
      timeoutMs: 5_000,
      provisionTimeout: 1_000,
    });
    const outcome = await CALLS[name]?.(client).then(
      () => "ok",
      (caught: unknown) => caught,
    );
    if (sent === 2) expect(outcome).toBe("ok");
    else expect(outcome).toBeInstanceOf(SIEConnectionError);
    expect(requests.get(id)).toBe(sent);
  });
});

describe("a stream that fails", () => {
  const STREAMS: Record<string, (client: SIEClient) => AsyncGenerator<unknown>> = {
    streamGenerate: (client) => client.streamGenerate("m", "x", { maxNewTokens: 1 }),
    streamChatCompletions: (client) => client.streamChatCompletions({ model: "m", messages: [] }),
  };

  async function streamFailure(name: string, fault: Fault) {
    counter += 1;
    const id = String(counter);
    const client = new SIEClient(`${origin}/${fault}/${id}`, { timeoutMs: 1_000 });
    const chunks: unknown[] = [];
    const error = await (async () => {
      for await (const chunk of STREAMS[name]?.(client) ?? []) chunks.push(chunk);
    })().catch((caught: unknown) => caught);
    return { error, chunks, sent: requests.get(id) };
  }

  it.each(Object.keys(STREAMS))("%s throws SIEConnectionError when it is cut", async (name) => {
    const { error, chunks, sent } = await streamFailure(name, "cutStream");
    expect(error).toMatchObject({ name: "SIEConnectionError", kind: "other" });
    expect((error as SIEConnectionError).message).toMatch(/^Connection lost during stream \(/);
    expect(chunks).toHaveLength(1);
    expect(sent).toBe(1);
  });

  it.each(Object.keys(STREAMS))(
    "%s ends at the timeout when an error body does not end",
    async (name) => {
      const { error } = await streamFailure(name, "hangError");
      expect(error).toMatchObject({ name: "SIEConnectionError", kind: "timeout" });
    },
  );
});

describe("watch()", () => {
  async function watched(path: string): Promise<unknown> {
    const client = new SIEClient(`${origin}/${path}`, { apiKey: "key-1", timeoutMs: 1_000 });
    for await (const message of client.watch("worker")) return message;
    return undefined;
  }

  it("sends the key and yields a message", async () => {
    upgradeAuthorization.length = 0;
    expect(await watched(`ws-text/${encodeURIComponent('{"a":1}')}`)).toEqual({ a: 1 });
    expect(upgradeAuthorization).toEqual(["Bearer key-1"]);
  });

  it.each([
    ["ends when the server closes the socket", "ws-close", undefined],
    ["ends when a reset follows the close", "ws-close-reset", undefined],
    ["throws SIEConnectionError when the connection breaks", "ws-cut", "other"],
  ])("%s, after the messages that came", async (_label, mode, kind) => {
    const client = new SIEClient(`${origin}/${mode}/1`, { timeoutMs: 1_000 });
    const messages: unknown[] = [];
    let error: unknown;
    try {
      for await (const message of client.watch("worker")) messages.push(message);
    } catch (caught) {
      error = caught;
    }
    expect(messages).toEqual([1]);
    if (kind === undefined) expect(error).toBeUndefined();
    else expect(error).toMatchObject({ name: "SIEConnectionError", kind });
  });

  it.each([
    ["a refused upgrade", "ws-refuse", "connect"],
    ["an unanswered upgrade", "ws-hang", "timeout"],
    ["a message that is not JSON", "ws-text/nope", "other"],
  ])("throws SIEConnectionError for %s", async (_label, path, kind) => {
    const error = await watched(path).catch((caught: unknown) => caught);
    expect(error).toBeInstanceOf(SIEConnectionError);
    expect((error as SIEConnectionError).kind).toBe(kind);
  });
});
