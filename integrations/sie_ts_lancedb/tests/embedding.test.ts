/**
 * Tests for SIE LanceDB embedding and reranker integration.
 */

import { createRequire } from "node:module";
import { SIEClient } from "@superlinked/sie-sdk";
import { beforeEach, describe, expect, it, vi } from "vitest";
import {
  SIEEmbeddingFunction,
  type SIEEmbeddingFunctionOptions,
  SIEReranker,
  type SIERerankerOptions,
} from "../src/index.js";

// LanceDB passes the reranker batches built by the `apache-arrow` it
// `require`s, so the tests build theirs the same way.
const arrow: typeof import("apache-arrow") = createRequire(import.meta.url)("apache-arrow");

function asConstructor<T extends object>(instance: T): () => T {
  return function constructorMock() {
    return instance;
  };
}

// Mock the SIEClient
vi.mock("@superlinked/sie-sdk", () => {
  const mockClient = {
    encode: vi.fn(),
    score: vi.fn(),
    getModel: vi.fn(),
    close: vi.fn(),
  };

  return {
    SIEClient: vi.fn().mockImplementation(asConstructor(mockClient)),
    toNumberArray: (arr: Float32Array | Int32Array | number[]) => Array.from(arr),
  };
});

describe("SIEEmbeddingFunction", () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  it("creates with default options", () => {
    const func = new SIEEmbeddingFunction();
    expect(func).toBeInstanceOf(SIEEmbeddingFunction);
  });

  it("creates with custom options", () => {
    const options: SIEEmbeddingFunctionOptions = {
      baseUrl: "http://custom:9090",
      model: "custom-model",
      instruction: "Represent:",
      outputDtype: "float16",
      gpu: "a100",
      timeout: 60000,
    };
    const func = new SIEEmbeddingFunction(options);
    expect(func).toBeInstanceOf(SIEEmbeddingFunction);
  });

  it("returns empty array for empty input", async () => {
    const func = new SIEEmbeddingFunction();
    const result = await func.generateEmbeddings([]);
    expect(result).toEqual([]);
  });

  it("generates dense embeddings for texts", async () => {
    const { SIEClient } = await import("@superlinked/sie-sdk");
    const mockEncode = vi
      .fn()
      .mockResolvedValue([
        { dense: new Float32Array([0.5, 0.25, 0.75]) },
        { dense: new Float32Array([1.0, 0.5, 0.25]) },
      ]);
    (SIEClient as unknown as ReturnType<typeof vi.fn>).mockImplementation(
      asConstructor({
        encode: mockEncode,
        getModel: vi.fn(),
        close: vi.fn(),
      }),
    );

    const func = new SIEEmbeddingFunction({ model: "BAAI/bge-m3" });
    const embeddings = await func.generateEmbeddings(["Hello world", "Goodbye world"]);

    expect(embeddings).toHaveLength(2);
    expect(embeddings[0]).toEqual([0.5, 0.25, 0.75]);
    expect(embeddings[1]).toEqual([1.0, 0.5, 0.25]);
  });

  it("calls encode with correct parameters", async () => {
    const { SIEClient } = await import("@superlinked/sie-sdk");
    const mockEncode = vi.fn().mockResolvedValue([{ dense: new Float32Array([0.5]) }]);
    (SIEClient as unknown as ReturnType<typeof vi.fn>).mockImplementation(
      asConstructor({
        encode: mockEncode,
        getModel: vi.fn(),
        close: vi.fn(),
      }),
    );

    const func = new SIEEmbeddingFunction({
      model: "test-model",
      instruction: "Represent this:",
      outputDtype: "float16",
    });

    await func.generateEmbeddings(["test text"]);

    expect(mockEncode).toHaveBeenCalledWith("test-model", [{ text: "test text" }], {
      outputTypes: ["dense"],
      instruction: "Represent this:",
      outputDtype: "float16",
    });
  });

  it("embedQuery passes isQuery: true", async () => {
    const { SIEClient } = await import("@superlinked/sie-sdk");
    const mockEncode = vi.fn().mockResolvedValue([{ dense: new Float32Array([0.5, 0.25]) }]);
    (SIEClient as unknown as ReturnType<typeof vi.fn>).mockImplementation(
      asConstructor({
        encode: mockEncode,
        getModel: vi.fn(),
        close: vi.fn(),
      }),
    );

    const func = new SIEEmbeddingFunction({ model: "test-model" });
    const result = await func.embedQuery("search text");

    expect(result).toEqual([0.5, 0.25]);
    expect(mockEncode).toHaveBeenCalledWith(
      "test-model",
      [{ text: "search text" }],
      expect.objectContaining({ isQuery: true }),
    );
  });

  it("embedDocuments does not pass isQuery", async () => {
    const { SIEClient } = await import("@superlinked/sie-sdk");
    const mockEncode = vi.fn().mockResolvedValue([{ dense: new Float32Array([0.5]) }]);
    (SIEClient as unknown as ReturnType<typeof vi.fn>).mockImplementation(
      asConstructor({
        encode: mockEncode,
        getModel: vi.fn(),
        close: vi.fn(),
      }),
    );

    const func = new SIEEmbeddingFunction({ model: "test-model" });
    await func.embedDocuments(["doc text"]);

    const callArgs = mockEncode.mock.calls[0]?.[2];
    expect(callArgs?.isQuery).toBeUndefined();
  });

  it("throws error when dense embedding is missing", async () => {
    const { SIEClient } = await import("@superlinked/sie-sdk");
    const mockEncode = vi.fn().mockResolvedValue([{ sparse: {} }]);
    (SIEClient as unknown as ReturnType<typeof vi.fn>).mockImplementation(
      asConstructor({
        encode: mockEncode,
        getModel: vi.fn(),
        close: vi.fn(),
      }),
    );

    const func = new SIEEmbeddingFunction();
    await expect(func.generateEmbeddings(["test"])).rejects.toThrow(
      "Encode result missing dense embedding",
    );
  });

  it("ndims queries server metadata", async () => {
    const { SIEClient } = await import("@superlinked/sie-sdk");
    const mockGetModel = vi.fn().mockResolvedValue({
      name: "BAAI/bge-m3",
      dims: { dense: 1024 },
      loaded: true,
      inputs: ["text"],
      outputs: ["dense"],
    });
    (SIEClient as unknown as ReturnType<typeof vi.fn>).mockImplementation(
      asConstructor({
        encode: vi.fn(),
        getModel: mockGetModel,
        close: vi.fn(),
      }),
    );

    const func = new SIEEmbeddingFunction({ model: "BAAI/bge-m3" });
    const dims = await func.ndims();

    expect(dims).toBe(1024);
    expect(mockGetModel).toHaveBeenCalledOnce();
  });

  it("ndims caches after first call", async () => {
    const { SIEClient } = await import("@superlinked/sie-sdk");
    const mockGetModel = vi.fn().mockResolvedValue({
      name: "test-model",
      dims: { dense: 384 },
      loaded: true,
      inputs: ["text"],
      outputs: ["dense"],
    });
    (SIEClient as unknown as ReturnType<typeof vi.fn>).mockImplementation(
      asConstructor({
        encode: vi.fn(),
        getModel: mockGetModel,
        close: vi.fn(),
      }),
    );

    const func = new SIEEmbeddingFunction({ model: "test-model" });
    await func.ndims();
    await func.ndims();

    expect(mockGetModel).toHaveBeenCalledOnce();
  });

  it("ndims throws for model without dense dims", async () => {
    const { SIEClient } = await import("@superlinked/sie-sdk");
    const mockGetModel = vi.fn().mockResolvedValue({
      name: "multivec-only",
      dims: { multivector: 128 },
      loaded: true,
      inputs: ["text"],
      outputs: ["multivector"],
    });
    (SIEClient as unknown as ReturnType<typeof vi.fn>).mockImplementation(
      asConstructor({
        encode: vi.fn(),
        getModel: mockGetModel,
        close: vi.fn(),
      }),
    );

    const func = new SIEEmbeddingFunction({ model: "multivec-only" });
    await expect(func.ndims()).rejects.toThrow("does not support dense");
  });
});

describe("SIEReranker", () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  it("creates with default options", () => {
    const reranker = new SIEReranker();
    expect(reranker).toBeInstanceOf(SIEReranker);
  });

  it("creates with custom options", () => {
    const options: SIERerankerOptions = {
      baseUrl: "http://custom:9090",
      model: "custom-reranker",
      column: "content",
      gpu: "a100",
      timeout: 60000,
    };
    const reranker = new SIEReranker(options);
    expect(reranker).toBeInstanceOf(SIEReranker);
  });

  it("rerankHybrid maps the server's item ids back to their rows", async () => {
    const { SIEClient } = await import("@superlinked/sie-sdk");
    const relevance: Record<string, number> = { "Doc A": 0.25, "Doc B": 0.75, "Doc C": 0.5 };
    // Mirrors the SIE server: entries sorted by relevance, each `itemId`
    // echoing the item's `id` or `item-<index>` without one.
    const mockScore = vi.fn(
      async (model: string, _query: unknown, items: { id?: string; text?: string }[]) => ({
        model,
        scores: items
          .map((item, index) => ({
            itemId: item.id ?? `item-${index}`,
            score: relevance[item.text ?? ""] ?? 0,
          }))
          .sort((a, b) => b.score - a.score)
          .map((entry, rank) => ({ ...entry, rank })),
      }),
    );
    (SIEClient as unknown as ReturnType<typeof vi.fn>).mockImplementation(
      asConstructor({
        score: mockScore,
        close: vi.fn(),
      }),
    );
    const vecResults = arrow.tableFromArrays({ text: ["Doc A", "Doc B"], _rowid: [0, 1] })
      .batches[0];
    const ftsResults = arrow.tableFromArrays({ text: ["Doc B", "Doc C"], _rowid: [1, 2] })
      .batches[0];
    if (!vecResults || !ftsResults) {
      throw new Error("Failed to build result batches");
    }

    const reranker = new SIEReranker();
    const batch = await reranker.rerankHybrid("query", vecResults, ftsResults);

    expect(rowsOf(batch)).toEqual([
      ["Doc B", 0.75],
      ["Doc C", 0.5],
      ["Doc A", 0.25],
    ]);
  });

  it.each([true, "0.8", Number.NaN, Number.POSITIVE_INFINITY, null, undefined, {}, 1e39, -1e39])(
    "rerankHybrid skips a score that is not a finite float32: %j",
    async (score) => {
      const { SIEClient } = await import("@superlinked/sie-sdk");
      const mockScore = vi.fn().mockResolvedValue({
        scores: [
          { itemId: "0", score, rank: 0 },
          { itemId: "1", score: 3e38, rank: 1 },
        ],
      });
      (SIEClient as unknown as ReturnType<typeof vi.fn>).mockImplementation(
        asConstructor({
          score: mockScore,
          close: vi.fn(),
        }),
      );
      const vecResults = arrow.tableFromArrays({ text: ["Doc A", "Doc B"], _rowid: [0, 1] })
        .batches[0];
      const ftsResults = arrow.tableFromArrays({ text: ["Doc B"], _rowid: [1] }).batches[0];
      if (!vecResults || !ftsResults) {
        throw new Error("Failed to build result batches");
      }

      const reranker = new SIEReranker();
      const batch = await reranker.rerankHybrid("query", vecResults, ftsResults);

      expect(rowsOf(batch)).toEqual([
        ["Doc B", Math.fround(3e38)],
        ["Doc A", null],
      ]);
    },
  );

  it("rerankHybrid ranks unscored rows last with a null score, and keeps ties in merge order", async () => {
    mockScores([
      { itemId: "1", score: -0.5 },
      { itemId: "3", score: -0.5 },
      { itemId: "2", score: -2 },
    ]);
    const vecResults = arrow.tableFromArrays({ text: ["Doc A", "Doc B"], _rowid: [0, 1] })
      .batches[0];
    const ftsResults = arrow.tableFromArrays({ text: ["Doc C", "Doc D"], _rowid: [2, 3] })
      .batches[0];
    if (!vecResults || !ftsResults) {
      throw new Error("Failed to build result batches");
    }

    const batch = await new SIEReranker().rerankHybrid("query", vecResults, ftsResults);

    expect(rowsOf(batch)).toEqual([
      ["Doc B", -0.5],
      ["Doc D", -0.5],
      ["Doc C", -2],
      ["Doc A", null],
    ]);
  });

  it("rerankHybrid keeps every column's type and values, and adds a nullable float32 score", async () => {
    mockScores([
      { itemId: "2", score: 0.9 },
      { itemId: "0", score: 0.1 },
    ]);
    const vector = new arrow.FixedSizeList(2, new arrow.Field("item", new arrow.Float32(), true));
    const vecResults = new arrow.Table({
      text: arrow.vectorFromArray(["Doc A", "Doc B"], new arrow.Utf8()),
      vector: arrow.vectorFromArray(
        [
          [1, 2],
          [3, 4],
        ],
        vector,
      ),
      _distance: arrow.vectorFromArray([0.1, 0.2], new arrow.Float32()),
      _rowid: arrow.vectorFromArray([0n, 1n], new arrow.Uint64()),
    }).batches[0];
    const ftsResults = new arrow.Table({
      text: arrow.vectorFromArray(["Doc B", "Doc C"], new arrow.Utf8()),
      vector: arrow.vectorFromArray(
        [
          [3, 4],
          [5, 6],
        ],
        vector,
      ),
      _score: arrow.vectorFromArray([0.7, 0.6], new arrow.Float32()),
      _rowid: arrow.vectorFromArray([1n, 2n], new arrow.Uint64()),
    }).batches[0];
    if (!vecResults || !ftsResults) {
      throw new Error("Failed to build result batches");
    }

    const batch = await new SIEReranker().rerankHybrid("query", vecResults, ftsResults);

    expect(
      batch.schema.fields.map((field) => [field.name, String(field.type), field.nullable]),
    ).toEqual([
      ["text", "Utf8", true],
      ["vector", "FixedSizeList[2]<Float32>", true],
      ["_distance", "Float32", true],
      ["_rowid", "Uint64", true],
      ["_score", "Float32", true],
      ["_relevance_score", "Float32", true],
    ]);
    expect(
      batch.toArray().map((row) => ({ ...row.toJSON(), vector: Array.from(row.vector) })),
    ).toEqual([
      {
        text: "Doc C",
        vector: [5, 6],
        _distance: null,
        _rowid: 2n,
        _score: Math.fround(0.6),
        _relevance_score: Math.fround(0.9),
      },
      {
        text: "Doc A",
        vector: [1, 2],
        _distance: Math.fround(0.1),
        _rowid: 0n,
        _score: null,
        _relevance_score: Math.fround(0.1),
      },
      {
        text: "Doc B",
        vector: [3, 4],
        _distance: Math.fround(0.2),
        _rowid: 1n,
        _score: null,
        _relevance_score: null,
      },
    ]);
  });

  it("rerankHybrid copies 64-bit time values exactly", async () => {
    mockScores([
      { itemId: "1", score: 0.9 },
      { itemId: "0", score: 0.1 },
    ]);
    // Present-day values with full sub-millisecond precision, some of them
    // either side of 2^40 ms (a float64 binade boundary, late 2004).
    const msBoundary = 2n ** 40n;
    const columns: Record<string, [import("apache-arrow").DataType, bigint[]]> = {
      ts_ns: [
        new arrow.TimestampNanosecond(),
        [1_765_432_109_876_543_211n, msBoundary * 1_000_000n - 1n],
      ],
      ts_ns_after: [
        new arrow.TimestampNanosecond(),
        [msBoundary * 1_000_000n + 1n, 1_765_432_109_876_543_299n],
      ],
      ts_us: [new arrow.TimestampMicrosecond(), [1_765_432_109_876_543n, msBoundary * 1_000n - 1n]],
      ts_us_after: [
        new arrow.TimestampMicrosecond(),
        [msBoundary * 1_000n + 1n, 1_765_432_109_876_547n],
      ],
      // Read back as float milliseconds, these microsecond values do not
      // convert to an integer again.
      ts_us_early: [new arrow.TimestampMicrosecond(), [261_328n, 1_037_390n]],
      ts_ms: [new arrow.TimestampMillisecond(), [1_765_432_109_876n, msBoundary]],
      ts_s: [new arrow.TimestampSecond(), [1_765_432_109n, 1_100_000_000n]],
      date_ms: [new arrow.DateMillisecond(), [1_765_411_200_000n, 1_100_000_000_000n]],
      time_ns: [new arrow.TimeNanosecond(), [86_399_999_999_999n, 1n]],
      duration_ns: [
        new arrow.Duration(arrow.TimeUnit.NANOSECOND),
        [1_765_432_109_876_543_211n, -1n],
      ],
    };
    const vectors: Record<string, import("apache-arrow").Vector> = {
      text: arrow.vectorFromArray(["Doc A", "Doc B"], new arrow.Utf8()),
      _rowid: arrow.vectorFromArray([0n, 1n], new arrow.Uint64()),
    };
    for (const [name, [type, values]] of Object.entries(columns)) {
      vectors[name] = arrow.makeVector(
        arrow.makeData({
          type,
          length: values.length,
          nullCount: 0,
          data: BigInt64Array.from(values),
        }),
      );
    }
    const vecResults = new arrow.Table(vectors).batches[0];
    const ftsResults = new arrow.Table({
      text: arrow.vectorFromArray([], new arrow.Utf8()),
      _rowid: arrow.vectorFromArray([], new arrow.Uint64()),
    }).batches[0];
    if (!vecResults || !ftsResults) {
      throw new Error("Failed to build result batches");
    }

    const batch = await new SIEReranker().rerankHybrid("query", vecResults, ftsResults);

    expect(batch.getChild("text")?.toArray()).toEqual(["Doc B", "Doc A"]);
    for (const [name, [type, values]] of Object.entries(columns)) {
      const column = batch.getChild(name);
      expect([name, String(column?.type)]).toEqual([name, String(type)]);
      const stored = (column?.data[0]?.values as BigInt64Array).subarray(0, batch.numRows);
      expect([name, Array.from(stored)]).toEqual([name, [values[1], values[0]]]);
    }
  });

  it("rerankHybrid keeps rows whose ids differ only beyond 2^53", async () => {
    mockScores([
      { itemId: "0", score: 0.2 },
      { itemId: "1", score: 0.1 },
    ]);
    const big = 2n ** 53n;
    const vecResults = new arrow.Table({
      text: arrow.vectorFromArray(["Doc A"], new arrow.Utf8()),
      _rowid: arrow.vectorFromArray([big], new arrow.Uint64()),
    }).batches[0];
    // Number() reads both 2^53 and 2^53 + 1 as 2^53.
    const ftsResults = new arrow.Table({
      text: arrow.vectorFromArray(["Doc A again", "Doc B"], new arrow.Utf8()),
      _rowid: arrow.vectorFromArray([big, big + 1n], new arrow.Uint64()),
    }).batches[0];
    if (!vecResults || !ftsResults) {
      throw new Error("Failed to build result batches");
    }

    const batch = await new SIEReranker().rerankHybrid("query", vecResults, ftsResults);

    expect(batch.getChild("text")?.toArray()).toEqual(["Doc A", "Doc B"]);
    expect(batch.getChild("_rowid")?.toArray()).toEqual(BigUint64Array.from([big, big + 1n]));
  });

  it("rerankHybrid keeps the key order and key type of map values", async () => {
    mockScores([{ itemId: "0", score: 0.5 }]);
    const entries = new arrow.Field(
      "entries",
      new arrow.Struct([
        new arrow.Field("key", new arrow.Int64(), false),
        new arrow.Field("value", new arrow.Utf8(), true),
      ]),
      false,
    );
    const attrs = new arrow.Map_(entries);
    const vecResults = new arrow.Table({
      text: arrow.vectorFromArray(["Doc A"], new arrow.Utf8()),
      attrs: arrow.vectorFromArray(
        [
          new Map([
            [10n, "ten"],
            [2n, "two"],
          ]),
        ],
        attrs,
      ),
      _rowid: arrow.vectorFromArray([0n], new arrow.Uint64()),
    }).batches[0];
    const ftsResults = vecResults?.slice(0, 0);
    if (!vecResults || !ftsResults) {
      throw new Error("Failed to build result batches");
    }

    const batch = await new SIEReranker().rerankHybrid("query", vecResults, ftsResults);

    expect(String(batch.getChild("attrs")?.type)).toBe(String(attrs));
    expect([...(batch.getChild("attrs")?.get(0) ?? [])]).toEqual([
      [10n, "ten"],
      [2n, "two"],
    ]);
  });

  it("rerankHybrid copies 64-bit times from sliced batches, with nulls and one-sided columns", async () => {
    mockScores([
      { itemId: "0", score: 0.1 },
      { itemId: "1", score: 0.3 },
      { itemId: "2", score: 0.2 },
    ]);
    const ns = (values: Array<bigint | null>) => {
      const builder = arrow.makeBuilder({
        type: new arrow.TimestampNanosecond(),
        nullValues: [null],
      });
      for (const value of values) {
        builder.append(value === null ? null : 0);
      }
      const vector = builder.finish().toVector();
      const stored = vector.data[0]?.values as BigInt64Array;
      values.forEach((value, i) => {
        if (value !== null) {
          stored[i] = value;
        }
      });
      return vector;
    };
    const all = new arrow.Table({
      text: arrow.vectorFromArray(["Doc Z", "Doc A", "Doc B"], new arrow.Utf8()),
      at: ns([1n, 1_765_432_109_876_543_211n, null]),
      vec_only: ns([2n, 1_765_432_109_876_543_299n, 1_765_432_109_876_543_201n]),
      _rowid: arrow.vectorFromArray([9n, 0n, 1n], new arrow.Uint64()),
    }).batches[0];
    const ftsResults = new arrow.Table({
      text: arrow.vectorFromArray(["Doc C"], new arrow.Utf8()),
      at: ns([1_100_000_000_000_000_001n]),
      _rowid: arrow.vectorFromArray([2n], new arrow.Uint64()),
    }).batches[0];
    // LanceDB can hand over a slice of a larger batch.
    const vecResults = all?.slice(1);
    if (!vecResults || !ftsResults) {
      throw new Error("Failed to build result batches");
    }

    const batch = await new SIEReranker().rerankHybrid("query", vecResults, ftsResults);

    const stored = (name: string) => {
      const column = batch.getChild(name);
      const values = column?.data[0]?.values as BigInt64Array;
      return Array.from({ length: batch.numRows }, (_, i) =>
        column?.isValid(i) ? values[i] : null,
      );
    };
    expect(batch.getChild("text")?.toArray()).toEqual(["Doc B", "Doc C", "Doc A"]);
    expect(stored("at")).toEqual([null, 1_100_000_000_000_000_001n, 1_765_432_109_876_543_211n]);
    expect(stored("vec_only")).toEqual([
      1_765_432_109_876_543_201n,
      null,
      1_765_432_109_876_543_299n,
    ]);
  });

  it("rerankHybrid copies timestamps beyond 2^53 milliseconds", async () => {
    mockScores([{ itemId: "0", score: 0.5 }]);
    const columns: Record<string, [import("apache-arrow").DataType, bigint]> = {
      ts_s: [new arrow.TimestampSecond(), 2n ** 60n],
      ts_ms: [new arrow.TimestampMillisecond(), 2n ** 60n],
      date_ms: [new arrow.DateMillisecond(), -(2n ** 60n)],
    };
    const vectors: Record<string, import("apache-arrow").Vector> = {
      text: arrow.vectorFromArray(["Doc A"], new arrow.Utf8()),
      _rowid: arrow.vectorFromArray([0n], new arrow.Uint64()),
    };
    for (const [name, [type, value]] of Object.entries(columns)) {
      vectors[name] = arrow.makeVector(
        arrow.makeData({ type, length: 1, nullCount: 0, data: BigInt64Array.from([value]) }),
      );
    }
    const vecResults = new arrow.Table(vectors).batches[0];
    const ftsResults = vecResults?.slice(0, 0);
    if (!vecResults || !ftsResults) {
      throw new Error("Failed to build result batches");
    }

    const batch = await new SIEReranker().rerankHybrid("query", vecResults, ftsResults);

    for (const [name, [, value]] of Object.entries(columns)) {
      expect([name, (batch.getChild(name)?.data[0]?.values as BigInt64Array)[0]]).toEqual([
        name,
        value,
      ]);
    }
  });

  it("rerankHybrid keeps struct fields whose names shadow object methods", async () => {
    mockScores([{ itemId: "0", score: 0.5 }]);
    const meta = new arrow.Struct([
      new arrow.Field("toJSON", new arrow.Utf8(), true),
      new arrow.Field("constructor", new arrow.Int32(), true),
    ]);
    const vecResults = new arrow.Table({
      text: arrow.vectorFromArray(["Doc A"], new arrow.Utf8()),
      meta: arrow.vectorFromArray([["json", 7]], meta),
      _rowid: arrow.vectorFromArray([0n], new arrow.Uint64()),
    }).batches[0];
    const ftsResults = vecResults?.slice(0, 0);
    if (!vecResults || !ftsResults) {
      throw new Error("Failed to build result batches");
    }

    const batch = await new SIEReranker().rerankHybrid("query", vecResults, ftsResults);

    expect([...(batch.getChild("meta")?.get(0) ?? [])]).toEqual([
      ["toJSON", "json"],
      ["constructor", 7],
    ]);
  });

  it("rerankHybrid keeps distinct dictionary values of a nested type", async () => {
    mockScores([
      { itemId: "0", score: 0.3 },
      { itemId: "1", score: 0.2 },
      { itemId: "2", score: 0.1 },
    ]);
    const list = new arrow.List(new arrow.Field("item", new arrow.Utf8(), true));
    const point = new arrow.Struct([new arrow.Field("x", new arrow.Int32(), true)]);
    const dictionaryColumn = (valueType: import("apache-arrow").DataType, values: unknown[]) =>
      arrow.makeVector(
        arrow.makeData({
          type: new arrow.Dictionary(valueType, new arrow.Int32()),
          length: values.length,
          nullCount: 0,
          data: Int32Array.from(values.keys()),
          dictionary: arrow.vectorFromArray(values, valueType),
        }),
      );
    const vecResults = new arrow.Table({
      text: arrow.vectorFromArray(["Doc A", "Doc B", "Doc C"], new arrow.Utf8()),
      tags: dictionaryColumn(list, [["a,b"], ["a", "b"], ["a,b"]]),
      point: dictionaryColumn(point, [[1], [2], [1]]),
      _rowid: arrow.vectorFromArray([0n, 1n, 2n], new arrow.Uint64()),
    }).batches[0];
    const ftsResults = vecResults?.slice(0, 0);
    if (!vecResults || !ftsResults) {
      throw new Error("Failed to build result batches");
    }

    const batch = await new SIEReranker().rerankHybrid("query", vecResults, ftsResults);

    const rows = Array.from({ length: batch.numRows }, (_, i) => [
      Array.from(batch.getChild("tags")?.get(i) ?? []),
      [...(batch.getChild("point")?.get(i) ?? [])],
    ]);
    expect(rows).toEqual([
      [["a,b"], [["x", 1]]],
      [["a", "b"], [["x", 2]]],
      [["a,b"], [["x", 1]]],
    ]);
    expect(String(batch.getChild("tags")?.type)).toBe(
      String(new arrow.Dictionary(list, new arrow.Int32())),
    );
  });

  it("rerankHybrid keeps non-finite and signed-zero floats distinct in a nested dictionary", async () => {
    const values = [
      [Number.NaN],
      [Number.POSITIVE_INFINITY],
      [Number.NEGATIVE_INFINITY],
      [null],
      [0],
      [-0],
    ];
    mockScores(values.map((_, i) => ({ itemId: String(i), score: 1 - i / 10 })));
    const list = new arrow.List(new arrow.Field("item", new arrow.Float64(), true));
    const vecResults = new arrow.Table({
      text: arrow.vectorFromArray(
        values.map((_, i) => `Doc ${i}`),
        new arrow.Utf8(),
      ),
      floats: arrow.makeVector(
        arrow.makeData({
          type: new arrow.Dictionary(list, new arrow.Int32()),
          length: values.length,
          nullCount: 0,
          data: Int32Array.from(values.keys()),
          dictionary: arrow.vectorFromArray(values, list),
        }),
      ),
      _rowid: arrow.vectorFromArray(
        values.map((_, i) => BigInt(i)),
        new arrow.Uint64(),
      ),
    }).batches[0];
    const ftsResults = vecResults?.slice(0, 0);
    if (!vecResults || !ftsResults) {
      throw new Error("Failed to build result batches");
    }

    const batch = await new SIEReranker().rerankHybrid("query", vecResults, ftsResults);

    const floats = batch.getChild("floats");
    const rows = Array.from({ length: batch.numRows }, (_, i) => Array.from(floats?.get(i) ?? []));
    expect(rows).toEqual([
      [Number.NaN],
      [Number.POSITIVE_INFINITY],
      [Number.NEGATIVE_INFINITY],
      [0],
      [0],
      [-0],
    ]);
    expect(Object.is(rows[4]?.[0], 0)).toBe(true);
    expect(Object.is(rows[5]?.[0], -0)).toBe(true);
    // Six distinct dictionary values; the null item is not kept as null (a
    // known limitation of the dictionary's value builder).
    expect(floats?.data[0]?.dictionary?.length).toBe(6);
  });

  it("rerankHybrid keeps signed zero in a float dictionary", async () => {
    mockScores([
      { itemId: "0", score: 0.2 },
      { itemId: "1", score: 0.1 },
    ]);
    const type = new arrow.Dictionary(new arrow.Float64(), new arrow.Int32());
    const vecResults = new arrow.Table({
      text: arrow.vectorFromArray(["Doc A", "Doc B"], new arrow.Utf8()),
      value: arrow.makeVector(
        arrow.makeData({
          type,
          length: 2,
          nullCount: 0,
          data: Int32Array.from([0, 1]),
          dictionary: arrow.vectorFromArray([0, -0], new arrow.Float64()),
        }),
      ),
      _rowid: arrow.vectorFromArray([0n, 1n], new arrow.Uint64()),
    }).batches[0];
    const ftsResults = vecResults?.slice(0, 0);
    if (!vecResults || !ftsResults) {
      throw new Error("Failed to build result batches");
    }

    const batch = await new SIEReranker().rerankHybrid("query", vecResults, ftsResults);

    const values = [batch.getChild("value")?.get(0), batch.getChild("value")?.get(1)];
    expect([Object.is(values[0], 0), Object.is(values[1], -0)]).toEqual([true, true]);
  });

  it("rerankHybrid reports a dictionary whose merged values exceed its index type", async () => {
    mockScores([]);
    const type = new arrow.Dictionary(new arrow.Utf8(), new arrow.Int8());
    const labels = (prefix: string, count: number) =>
      arrow.makeVector(
        arrow.makeData({
          type,
          length: count,
          nullCount: 0,
          data: Int8Array.from({ length: count }, (_, i) => i),
          dictionary: arrow.vectorFromArray(
            Array.from({ length: count }, (_, i) => `${prefix}${i}`),
            new arrow.Utf8(),
          ),
        }),
      );
    const side = (prefix: string, count: number, firstRowId: number) =>
      new arrow.Table({
        text: arrow.vectorFromArray(
          Array.from({ length: count }, (_, i) => `${prefix} ${i}`),
          new arrow.Utf8(),
        ),
        label: labels(prefix, count),
        _rowid: arrow.vectorFromArray(
          Array.from({ length: count }, (_, i) => BigInt(firstRowId + i)),
          new arrow.Uint64(),
        ),
      }).batches[0];
    // 64 + 65 distinct labels: more than the 128 an Int8 index can address.
    const vecResults = side("v", 64, 0);
    const ftsResults = side("f", 65, 1000);
    if (!vecResults || !ftsResults) {
      throw new Error("Failed to build result batches");
    }

    await expect(new SIEReranker().rerankHybrid("query", vecResults, ftsResults)).rejects.toThrow(
      'column "label"',
    );
  });

  it("rerankHybrid replaces an input _relevance_score column", async () => {
    mockScores([{ itemId: "0", score: 0.5 }]);
    const vecResults = new arrow.Table({
      text: arrow.vectorFromArray(["Doc A"], new arrow.Utf8()),
      _relevance_score: arrow.vectorFromArray([100], new arrow.Float64()),
      _rowid: arrow.vectorFromArray([0n], new arrow.Uint64()),
    }).batches[0];
    const ftsResults = vecResults?.slice(0, 0);
    if (!vecResults || !ftsResults) {
      throw new Error("Failed to build result batches");
    }

    const batch = await new SIEReranker().rerankHybrid("query", vecResults, ftsResults);

    expect(batch.schema.fields.map((field) => [field.name, String(field.type)])).toEqual([
      ["text", "Utf8"],
      ["_rowid", "Uint64"],
      ["_relevance_score", "Float32"],
    ]);
    expect(batch.getChild("_relevance_score")?.get(0)).toBe(0.5);
  });

  it("rerankHybrid scores a configured _relevance_score column and then replaces it", async () => {
    const mockScore = mockScores([{ itemId: "0", score: 0.5 }]);
    const vecResults = new arrow.Table({
      _relevance_score: arrow.vectorFromArray(["Doc A"], new arrow.Utf8()),
      _rowid: arrow.vectorFromArray([0n], new arrow.Uint64()),
    }).batches[0];
    const ftsResults = vecResults?.slice(0, 0);
    if (!vecResults || !ftsResults) {
      throw new Error("Failed to build result batches");
    }

    const batch = await new SIEReranker({ column: "_relevance_score" }).rerankHybrid(
      "query",
      vecResults,
      ftsResults,
    );

    expect(mockScore.mock.calls[0]?.[2]).toEqual([{ id: "0", text: "Doc A" }]);
    expect(batch.schema.fields.map((field) => [field.name, String(field.type)])).toEqual([
      ["_rowid", "Uint64"],
      ["_relevance_score", "Float32"],
    ]);
    expect(batch.getChild("_relevance_score")?.get(0)).toBe(0.5);
  });

  it("rerankHybrid makes a field nullable when either side allows null", async () => {
    mockScores([
      { itemId: "0", score: 0.2 },
      { itemId: "1", score: 0.1 },
    ]);
    const vecResults = new arrow.Table(
      new arrow.Schema([
        new arrow.Field("text", new arrow.Utf8(), false),
        new arrow.Field("label", new arrow.Utf8(), false),
        new arrow.Field("_rowid", new arrow.Uint64(), false),
      ]),
      {
        text: arrow.vectorFromArray(["Doc A"], new arrow.Utf8()),
        label: arrow.vectorFromArray(["a"], new arrow.Utf8()),
        _rowid: arrow.vectorFromArray([0n], new arrow.Uint64()),
      },
    ).batches[0];
    const ftsResults = new arrow.Table(
      new arrow.Schema([
        new arrow.Field("text", new arrow.Utf8(), false),
        new arrow.Field("label", new arrow.Utf8(), true),
        new arrow.Field("_rowid", new arrow.Uint64(), false),
      ]),
      {
        text: arrow.vectorFromArray(["Doc B"], new arrow.Utf8()),
        label: arrow.vectorFromArray([null], new arrow.Utf8()),
        _rowid: arrow.vectorFromArray([1n], new arrow.Uint64()),
      },
    ).batches[0];
    if (!vecResults || !ftsResults) {
      throw new Error("Failed to build result batches");
    }

    const batch = await new SIEReranker().rerankHybrid("query", vecResults, ftsResults);

    expect(batch.schema.fields.map((field) => [field.name, field.nullable])).toEqual([
      ["text", false],
      ["label", true],
      ["_rowid", false],
      ["_relevance_score", true],
    ]);
    expect(batch.getChild("label")?.toArray()).toEqual(["a", null]);
  });

  it("rerankHybrid returns an empty batch when nothing matched and the results have no text column", async () => {
    const mockScore = mockScores([]);
    // The schemas LanceDB passes when neither sub-query matched anything.
    const empty = (score: string) =>
      new arrow.Table({
        [score]: arrow.vectorFromArray([], new arrow.Float32()),
        _rowid: arrow.vectorFromArray([], new arrow.Uint64()),
      }).batches[0] ??
      new arrow.RecordBatch(
        new arrow.Schema([
          new arrow.Field(score, new arrow.Float32(), true),
          new arrow.Field("_rowid", new arrow.Uint64(), true),
        ]),
      );
    const batch = await new SIEReranker().rerankHybrid(
      "query",
      empty("_distance"),
      empty("_score"),
    );

    expect(batch.numRows).toBe(0);
    expect(batch.schema.fields.map((field) => field.name)).toEqual([
      "_distance",
      "_rowid",
      "_score",
      "_relevance_score",
    ]);
    expect(mockScore).not.toHaveBeenCalled();
  });

  it("rerankHybrid returns an empty batch with a score column without calling the server", async () => {
    const mockScore = mockScores([]);
    const empty = new arrow.Table({
      text: arrow.vectorFromArray([], new arrow.Utf8()),
      _rowid: arrow.vectorFromArray([], new arrow.Uint64()),
    });
    const vecResults = new arrow.RecordBatch(
      empty.schema,
      arrow.makeData({
        type: new arrow.Struct(empty.schema.fields),
        length: 0,
        nullCount: 0,
        children: empty.schema.fields.map((field) =>
          arrow.makeData({ type: field.type, length: 0 }),
        ),
      }),
    );

    const batch = await new SIEReranker().rerankHybrid("query", vecResults, vecResults);

    expect(batch.numRows).toBe(0);
    expect(batch.schema.fields.map((field) => [field.name, String(field.type)])).toEqual([
      ["text", "Utf8"],
      ["_rowid", "Uint64"],
      ["_relevance_score", "Float32"],
    ]);
    expect(mockScore).not.toHaveBeenCalled();
  });

  it("rerankHybrid names the text column when the results do not have it", async () => {
    mockScores([]);
    const vecResults = arrow.tableFromArrays({ body: ["Doc A"], _rowid: [0] }).batches[0];
    if (!vecResults) {
      throw new Error("Failed to build result batches");
    }

    await expect(new SIEReranker().rerankHybrid("query", vecResults, vecResults)).rejects.toThrow(
      'column "text"',
    );
  });
});

/** `[text, _relevance_score]` for each row of a reranked batch, in order. */
function rowsOf(batch: import("apache-arrow").RecordBatch): unknown[][] {
  return Array.from({ length: batch.numRows }, (_, i) => [
    batch.getChild("text")?.get(i),
    batch.getChild("_relevance_score")?.get(i),
  ]);
}

/** Make the mocked client's `score` reply with these entries. */
function mockScores(entries: Array<{ itemId: string; score: unknown }>) {
  const mockScore = vi.fn().mockResolvedValue({
    model: "test-reranker",
    scores: entries.map((entry, rank) => ({ ...entry, rank })),
  });
  (SIEClient as unknown as ReturnType<typeof vi.fn>).mockImplementation(
    asConstructor({ score: mockScore, close: vi.fn() }),
  );
  return mockScore;
}
