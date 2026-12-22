/**
 * SIEReranker inside a real LanceDB hybrid query.
 *
 * LanceDB keeps the rows a custom reranker returns in the order it returns
 * them and cuts them to the query's limit, so the reranker itself must sort
 * by score and return a batch LanceDB can read back.
 */

import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import * as lancedb from "@lancedb/lancedb";
import type { SIEClient } from "@superlinked/sie-sdk";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { SIEReranker } from "../src/index.js";

const ROWS = [
  { text: "red apple", vector: [0, 0] },
  { text: "green apple", vector: [10, 10] },
  { text: "blue sky", vector: [0, 1] },
  { text: "grey sky", vector: [20, 20] },
];

/** A client whose `score` replies like the server, from a fixed score per text. */
function stubClient(relevance: Record<string, number>): SIEClient {
  return {
    async score(_model: string, _query: unknown, items: Array<{ id: string; text: string }>) {
      const scores = items
        .filter((item) => item.text in relevance)
        .map((item) => ({ itemId: item.id, score: relevance[item.text] as number }))
        .sort((a, b) => b.score - a.score)
        .map((entry, rank) => ({ ...entry, rank }));
      return { model: "test-reranker", scores };
    },
    async close() {},
  } as unknown as SIEClient;
}

describe("SIEReranker in a LanceDB hybrid query", () => {
  let dir: string;
  let table: lancedb.Table;

  beforeEach(async () => {
    dir = await mkdtemp(join(tmpdir(), "sie-lancedb-"));
    const db = await lancedb.connect(dir);
    table = await db.createTable("docs", ROWS);
    await table.createIndex("text", { config: lancedb.Index.fts() });
  });

  afterEach(async () => {
    table.close();
    await rm(dir, { recursive: true, force: true });
  });

  function hybrid(relevance: Record<string, number>) {
    const reranker = new SIEReranker({ client: stubClient(relevance) });
    return table.query().fullTextSearch("apple").nearestTo([0, 0]).rerank(reranker);
  }

  const RELEVANCE = { "red apple": 0.1, "green apple": 0.9, "blue sky": 0.5, "grey sky": 0.3 };

  it("ranks rows by SIE score, and the limit keeps the best, with the vector column", async () => {
    const rows = await hybrid(RELEVANCE).limit(2).toArray();

    expect(rows.map((row) => [row.text, row._relevance_score])).toEqual([
      ["green apple", Math.fround(0.9)],
      ["blue sky", Math.fround(0.5)],
    ]);
    expect(rows.map((row) => Array.from(row.vector as Iterable<number>))).toEqual([
      [10, 10],
      [0, 1],
    ]);
  });

  it("ranks rows by SIE score, and the limit keeps the best, with only the text column", async () => {
    const rows = await hybrid(RELEVANCE).select(["text"]).limit(2).toArray();

    expect(rows.map((row) => [row.text, row._relevance_score])).toEqual([
      ["green apple", Math.fround(0.9)],
      ["blue sky", Math.fround(0.5)],
    ]);
  });

  it("returns no rows, without failing, when the filter matches nothing", async () => {
    const rows = await hybrid(RELEVANCE).where("text = 'no such document'").limit(2).toArray();

    expect(rows).toEqual([]);
  });

  it("ranks a row the reply left unscored last, with a null score", async () => {
    const { "green apple": _, ...withoutGreenApple } = RELEVANCE;

    const rows = await hybrid(withoutGreenApple).limit(10).toArray();

    const last = rows.at(-1);
    expect([last?.text, last?._relevance_score]).toEqual(["green apple", null]);
    const scored = rows.slice(0, -1).map((row) => row._relevance_score as number);
    expect(scored).toEqual([...scored].sort((a, b) => b - a));
    expect(scored.every((score) => typeof score === "number")).toBe(true);
  });
});
