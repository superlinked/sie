/**
 * SIEEmbeddingFunction inside a real LanceDB table.
 *
 * LanceDB saves the function's options in the table's schema and builds a new
 * instance from them to embed added rows and text queries, so these tests go
 * through a table instead of calling the methods directly.
 */

import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import * as lancedb from "@lancedb/lancedb";
import { LanceSchema, getRegistry } from "@lancedb/lancedb/embedding";
import { SIEClient } from "@superlinked/sie-sdk";
import { Field, FixedSizeList, Float16, Float32, Utf8 } from "apache-arrow";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { SIEEmbeddingFunction } from "../src/index.js";

const VECTORS: Record<string, number[]> = {
  "red apple": [1, 0],
  "blue sky": [0, 1],
  fruit: [0.75, 0.25],
};

const OPTIONS = { baseUrl: "http://sie.test:9090", model: "test-model" };

describe("SIEEmbeddingFunction in a LanceDB table", () => {
  let dir: string;
  let db: lancedb.Connection;

  beforeEach(async () => {
    dir = await mkdtemp(join(tmpdir(), "sie-lancedb-"));
    db = await lancedb.connect(dir);
  });

  afterEach(async () => {
    vi.restoreAllMocks();
    db.close();
    await rm(dir, { recursive: true, force: true });
  });

  /** Replies like the server, from a fixed vector per text. */
  function stubEncode() {
    return vi
      .spyOn(SIEClient.prototype, "encode")
      .mockImplementation((async (_model: string, items: Array<{ text: string }>) =>
        items.map(({ text }) => ({ dense: new Float32Array(VECTORS[text] ?? []) }))) as never);
  }

  function schemaFor(func: SIEEmbeddingFunction) {
    return LanceSchema({ text: func.sourceField(), vector: func.vectorField({ dims: 2 }) });
  }

  it("embeds added rows as documents and a text search as a query", async () => {
    const encode = stubEncode();
    const func = new SIEEmbeddingFunction({ ...OPTIONS, instruction: "Represent:" });
    const table = await db.createEmptyTable("docs", schemaFor(func));

    await table.add([{ text: "red apple" }, { text: "blue sky" }]);
    const rows = await table.search("fruit").limit(2).toArray();

    expect(rows.map((row) => [row.text, Array.from(row.vector as Iterable<number>)])).toEqual([
      ["red apple", [1, 0]],
      ["blue sky", [0, 1]],
    ]);
    const options = { outputTypes: ["dense"], instruction: "Represent:", outputDtype: undefined };
    expect(encode.mock.calls).toEqual([
      ["test-model", [{ text: "red apple" }, { text: "blue sky" }], options],
      ["test-model", [{ text: "fruit" }], { ...options, isQuery: true }],
    ]);
  });

  it("embeds with the saved options after the table is reopened", async () => {
    const encode = stubEncode();
    await db.createEmptyTable("docs", schemaFor(new SIEEmbeddingFunction(OPTIONS)));

    const table = await (await lancedb.connect(dir)).openTable("docs");
    await table.add([{ text: "red apple" }]);

    expect(encode.mock.contexts.map((client) => (client as SIEClient).getBaseUrl())).toEqual([
      OPTIONS.baseUrl,
    ]);
    expect(await table.countRows()).toBe(1);
  });

  it("is registered as sie", async () => {
    expect(await getRegistry().get("sie")?.create(OPTIONS)).toBeInstanceOf(SIEEmbeddingFunction);
  });

  it("works from a second copy of the package in one process", async () => {
    stubEncode();
    vi.resetModules();
    const { SIEEmbeddingFunction: Second } = await import("../src/index.js");
    expect(Second).not.toBe(SIEEmbeddingFunction);

    const table = await db.createEmptyTable("docs", schemaFor(new Second(OPTIONS)));
    await table.add([{ text: "red apple" }]);

    expect(await table.search("fruit").limit(1).toArray()).toHaveLength(1);
  });

  it("saves the options without the client, and refuses a client without a baseUrl", () => {
    const client = new SIEClient("http://other.test", { apiKey: "secret" });

    expect(new SIEEmbeddingFunction({ ...OPTIONS, client }).toJSON()).toEqual(OPTIONS);
    expect(() => schemaFor(new SIEEmbeddingFunction({ client }))).toThrow("needs `baseUrl` too");
  });

  it("takes the vector type from dims, a datatype or a resolved ndims()", async () => {
    vi.spyOn(SIEClient.prototype, "getModel").mockResolvedValue({ dims: { dense: 3 } } as never);
    const func = new SIEEmbeddingFunction(OPTIONS);
    const list = (dims: number, type: Float32 | Float16) =>
      String(new FixedSizeList(dims, new Field("item", type, true)));
    const typeOf = (...args: Parameters<typeof func.vectorField>) =>
      String(func.vectorField(...args)[0]);

    expect(() => func.vectorField()).toThrow("needs `dims`");
    expect(() => func.vectorField(new Utf8())).toThrow("needs a float or FixedSizeList");
    expect(typeOf({ dims: 2 })).toBe(list(2, new Float32()));
    expect(typeOf({ dims: 2, datatype: new Float16() })).toBe(list(2, new Float16()));
    expect(typeOf(new FixedSizeList(4, new Field("item", new Float32(), true)))).toBe(
      list(4, new Float32()),
    );

    await func.ndims();
    expect(typeOf()).toBe(list(3, new Float32()));
    expect(typeOf(new Float16())).toBe(list(3, new Float16()));
  });
});
