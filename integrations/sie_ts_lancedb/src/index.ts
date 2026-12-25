/**
 * SIE embedding function and reranker for LanceDB.
 *
 * Provides LanceDB-native components that use SIE for inference:
 * - SIEEmbeddingFunction: Dense embeddings registered as "sie" in LanceDB's registry
 * - SIEReranker: Cross-encoder reranking for hybrid search pipelines
 *
 * @example
 * ```typescript
 * import { connect } from "@lancedb/lancedb";
 * import { LanceSchema } from "@lancedb/lancedb/embedding";
 * import { SIEEmbeddingFunction } from "@superlinked/sie-lancedb";
 *
 * const func = new SIEEmbeddingFunction({ model: "BAAI/bge-m3" });
 * const schema = LanceSchema({
 *   text: func.sourceField(),
 *   vector: func.vectorField({ dims: 1024 }),
 * });
 *
 * const db = await connect("/tmp/lancedb");
 * const table = await db.createEmptyTable("docs", schema);
 * await table.add([{ text: "Hello world" }]);  // auto-embeds
 *
 * const results = await table.search("hello").limit(5).toArray();
 * ```
 */

import { createRequire } from "node:module";
import {
  type EmbeddingFunction,
  TextEmbeddingFunction,
  getRegistry,
  register,
} from "@lancedb/lancedb/embedding";
import {
  type EncodeOptions,
  type EncodeResult,
  type OutputDType,
  SIEClient,
  type SIEClientOptions,
  type ScoreResult,
  toNumberArray,
} from "@superlinked/sie-sdk";

/**
 * Configuration options for SIEEmbeddingFunction.
 */
export interface SIEEmbeddingFunctionOptions {
  /** URL of the SIE server. @default "http://localhost:8080" */
  baseUrl?: string;
  /** Model name/ID to use for encoding. @default "BAAI/bge-m3" */
  model?: string;
  /**
   * Optional pre-configured SIEClient instance. A client cannot be saved in a
   * table's schema, so pass `baseUrl` too when using `LanceSchema`: LanceDB
   * builds its own instance from the saved options to embed rows and queries.
   */
  client?: SIEClient;
  /** Instruction prefix for instruction-tuned models (e.g., E5). */
  instruction?: string;
  /** Output data type: "float32" (default), "float16", "int8", "binary". */
  outputDtype?: string;
  /** Target GPU type for routing (e.g., "l4", "a100-80gb"). */
  gpu?: string;
  /** Request timeout in milliseconds. @default 180000 */
  timeout?: number;
}

/**
 * Dense text embeddings via SIE for LanceDB.
 *
 * Extends LanceDB's TextEmbeddingFunction. Embeddings are computed
 * automatically when using `sourceField()` / `vectorField()` schema helpers.
 *
 * Pass `{ dims }` to `vectorField()`, or await `ndims()` first, for schema definition.
 * `ndims()` queries the `/v1/models` metadata API (lightweight, no model loading).
 *
 * LanceDB saves the options (except `client`) in the table's schema, and a
 * process that opens the table must import this package. Do not put a secret
 * in them: use LanceDB's `$var:name` syntax for such a value.
 *
 * @example
 * ```typescript
 * import { SIEEmbeddingFunction } from "@superlinked/sie-lancedb";
 * import { LanceSchema } from "@lancedb/lancedb/embedding";
 *
 * const func = new SIEEmbeddingFunction({ model: "BAAI/bge-m3" });
 * const schema = LanceSchema({
 *   text: func.sourceField(),
 *   vector: func.vectorField({ dims: 1024 }),
 * });
 * ```
 */
export class SIEEmbeddingFunction extends TextEmbeddingFunction<SIEEmbeddingFunctionOptions> {
  private readonly model: string;
  private readonly baseUrl: string;
  private readonly instruction: string | undefined;
  private readonly outputDtype: string | undefined;
  private readonly clientOptions: SIEClientOptions;
  private _client: SIEClient | undefined;
  private _ndims: number | undefined;
  private readonly serializable: boolean;

  constructor({ client, ...options }: SIEEmbeddingFunctionOptions = {}) {
    super();
    const {
      baseUrl = "http://localhost:8080",
      model = "BAAI/bge-m3",
      instruction,
      outputDtype,
      gpu,
      timeout = 180_000,
    } = this.resolveVariables(options);
    this.serializable = client === undefined || options.baseUrl !== undefined;

    this.baseUrl = baseUrl;
    this.model = model;
    this._client = client;
    this.instruction = instruction;
    this.outputDtype = outputDtype;
    this.clientOptions = { timeout, gpu };
  }

  private get client(): SIEClient {
    if (!this._client) {
      this._client = new SIEClient(this.baseUrl, this.clientOptions);
    }
    return this._client;
  }

  /** The options LanceDB saves in the table's schema. */
  override toJSON(): Record<string, unknown> {
    if (!this.serializable) {
      // The saved options would name the default server, not the client's.
      throw new Error(
        "SIEEmbeddingFunction with a `client` needs `baseUrl` too, to be saved in a table's schema",
      );
    }
    return super.toJSON();
  }

  /**
   * The vector column for `LanceSchema`.
   *
   * @param optionsOrDatatype - `{ dims, datatype }`, or a datatype alone. The
   * datatype is a float type (default Float32) or a whole FixedSizeList. `dims`
   * may be left out once `ndims()` has resolved.
   */
  override vectorField(
    optionsOrDatatype: Parameters<EmbeddingFunction["vectorField"]>[0] = {},
  ): ReturnType<EmbeddingFunction["vectorField"]> {
    const arrow = lanceArrow();
    // Built here because LanceDB's own version refuses `dims` without a
    // datatype and reads `ndims()` synchronously.
    const { datatype = new arrow.Float32(), dims = this._ndims } =
      "typeId" in optionsOrDatatype
        ? { datatype: optionsOrDatatype }
        : (optionsOrDatatype as { datatype?: import("apache-arrow").DataType; dims?: number });

    let vectorType: import("apache-arrow").DataType;
    if (arrow.DataType.isFixedSizeList(datatype)) {
      vectorType = datatype;
    } else if (!arrow.DataType.isFloat(datatype)) {
      throw new Error("vectorField() needs a float or FixedSizeList datatype");
    } else if (dims === undefined) {
      throw new Error("vectorField() needs `dims`: pass it, or await ndims() first");
    } else {
      vectorType = new arrow.FixedSizeList(dims, new arrow.Field("item", datatype, true));
    }
    return [vectorType, new Map([["vector_column_for", this]])];
  }

  /**
   * Return embedding dimensionality from /v1/models metadata, as a
   * `Promise<number>`.
   *
   * Queries the SIE server's model config (lightweight GET, no model
   * loading or inference). Cached after first call.
   */
  // LanceDB types ndims() as a synchronous number, which a network lookup
  // cannot give, and `Promise<number>` would not type-check as an override.
  // biome-ignore lint/suspicious/noExplicitAny: see above
  override ndims(): any {
    return this.fetchNdims();
  }

  private async fetchNdims(): Promise<number> {
    if (this._ndims === undefined) {
      const info = await this.client.getModel(this.model);
      if (!info?.dims?.dense) {
        throw new Error(`Model "${this.model}" does not support dense embeddings`);
      }
      this._ndims = info.dims.dense;
    }
    return this._ndims;
  }

  /**
   * Generate dense embeddings for a list of texts.
   *
   * @param texts - Texts to embed.
   * @returns Array of embedding vectors.
   */
  async generateEmbeddings(texts: string[]): Promise<number[][]> {
    if (texts.length === 0) {
      return [];
    }

    const items = texts.map((text) => ({ text }));
    const options: EncodeOptions = {
      outputTypes: ["dense"],
      instruction: this.instruction,
      outputDtype: this.outputDtype as OutputDType | undefined,
    };

    const results = await this.client.encode(this.model, items, options);
    return (results as EncodeResult[]).map((result) => this.extractDense(result));
  }

  /**
   * Embed documents (no isQuery flag).
   */
  async embedDocuments(texts: string[]): Promise<number[][]> {
    return this.generateEmbeddings(texts);
  }

  /**
   * Embed a single query (passes isQuery: true for asymmetric models).
   */
  async embedQuery(text: string): Promise<number[]> {
    const items = [{ text }];
    const options: EncodeOptions = {
      outputTypes: ["dense"],
      instruction: this.instruction,
      outputDtype: this.outputDtype as OutputDType | undefined,
      isQuery: true,
    };

    const results = await this.client.encode(this.model, items, options);
    return this.extractDense((results as EncodeResult[])[0] as EncodeResult);
  }

  /** Called by LanceDB to embed a text query, such as `table.search("...")`. */
  override async computeQueryEmbeddings(text: string): Promise<number[]> {
    return this.embedQuery(text);
  }

  private extractDense(result: EncodeResult): number[] {
    const dense = result.dense;
    if (!dense) {
      throw new Error("Encode result missing dense embedding");
    }
    return toNumberArray(dense);
  }

  async close(): Promise<void> {
    if (this._client) {
      await this._client.close();
    }
  }
}

// A process can load both the ESM and the CommonJS build of this package, and
// LanceDB throws when a name is registered twice. The second class only gets
// the name, in the metadata key LanceDB's register() sets, so that its tables
// are saved as "sie" too.
if (!getRegistry().get("sie")) {
  register("sie")(SIEEmbeddingFunction);
} else {
  (
    Reflect as unknown as { defineMetadata(key: string, value: string, target: object): void }
  ).defineMetadata("lancedb::embedding::name", "sie", SIEEmbeddingFunction);
}

/**
 * Configuration options for SIEReranker.
 */
export interface SIERerankerOptions {
  /** URL of the SIE server. @default "http://localhost:8080" */
  baseUrl?: string;
  /** Reranker model name/ID. @default "jinaai/jina-reranker-v2-base-multilingual" */
  model?: string;
  /** Name of the text column to score. @default "text" */
  column?: string;
  /** Optional pre-configured SIEClient instance. */
  client?: SIEClient;
  /** Target GPU type for routing. */
  gpu?: string;
  /** Request timeout in milliseconds. @default 180000 */
  timeout?: number;
}

/** Largest finite float32, the bound of the `_relevance_score` column. */
const FLOAT32_MAX = 3.4028234663852886e38;

/**
 * Return a reply score when it is a finite number within the float32 range.
 * Nothing is coerced: a boolean, string or other value, NaN, an infinity or
 * a value the column would store as an infinity is refused.
 */
function float32Score(value: unknown): number | undefined {
  return typeof value === "number" && Number.isFinite(value) && Math.abs(value) <= FLOAT32_MAX
    ? value
    : undefined;
}

/**
 * The `apache-arrow` module LanceDB itself uses. LanceDB is a CommonJS
 * package that `require`s `apache-arrow` and only serializes a batch built
 * by that same module instance; a batch from the package's ES module build
 * (what `import()` loads) or from any other copy cannot be serialized back.
 * So the reranker builds its result with `require("apache-arrow")`, which
 * resolves to the copy LanceDB shares as its peer dependency.
 */
function lanceArrow(): typeof import("apache-arrow") {
  return createRequire(import.meta.url)("apache-arrow");
}

/** One merged result row: the batch it comes from and its index there. */
interface RowSource {
  batch: import("apache-arrow").RecordBatch;
  index: number;
}

/**
 * A cell value of type `type` in the plain form an Arrow builder appends.
 * Nested cells are read as Arrow vectors and rows, which a builder does not
 * take: a list or fixed-size list becomes an array, a struct an array of its
 * field values in field order (a struct builder reads an array by position,
 * so a field named like an object method, such as `toJSON`, is read as the
 * field), a map a `Map` built from its entries in order (so keys keep their
 * order and type), and a dictionary value is converted by its value type.
 * Other values pass through.
 */
function plainValue(
  arrow: typeof import("apache-arrow"),
  value: unknown,
  type: import("apache-arrow").DataType,
): unknown {
  if (value === null || value === undefined) {
    return null;
  }
  if (arrow.DataType.isList(type) || arrow.DataType.isFixedSizeList(type)) {
    const item = (type.children[0] as import("apache-arrow").Field).type;
    return Array.from(value as Iterable<unknown>, (entry) => plainValue(arrow, entry, item));
  }
  if (arrow.DataType.isStruct(type)) {
    return Array.from(value as Iterable<[string, unknown]>, ([, entry], i) =>
      plainValue(arrow, entry, (type.children[i] as import("apache-arrow").Field).type),
    );
  }
  if (arrow.DataType.isDictionary(type)) {
    return plainValue(arrow, value, type.dictionary);
  }
  if (arrow.DataType.isMap(type)) {
    const [key, item] = (type.children[0] as import("apache-arrow").Field).type.children as [
      import("apache-arrow").Field,
      import("apache-arrow").Field,
    ];
    return new Map(
      Array.from(value as Iterable<[unknown, unknown]>, ([entryKey, entryValue]) => [
        plainValue(arrow, entryKey, key.type),
        plainValue(arrow, entryValue, item.type),
      ]),
    );
  }
  return value;
}

/**
 * A key that tells plain dictionary values apart. Arrow's dictionary builder
 * keys a value by `${value}`, which gives every struct value the same key,
 * lists such as `["a,b"]` and `["a", "b"]` the same key, and 0 and -0 the
 * same key, so every dictionary is keyed by this serialization instead.
 * Numbers JSON cannot write (NaN, the infinities, -0) are tagged so they stay
 * distinct.
 */
function dictionaryKey(value: unknown): string {
  return JSON.stringify(value, (_, item) => {
    // JSON writes NaN and the infinities as null and -0 as 0.
    if (typeof item === "number" && (!Number.isFinite(item) || Object.is(item, -0))) {
      return { number: Object.is(item, -0) ? "-0" : String(item) };
    }
    if (typeof item === "bigint") {
      return { bigint: String(item) };
    }
    if (item instanceof Map) {
      return { map: [...item] };
    }
    if (ArrayBuffer.isView(item)) {
      return { bytes: Array.from(item as Uint8Array) };
    }
    return item;
  });
}

/** Builder options for a column of `type`. */
function builderOptions(
  arrow: typeof import("apache-arrow"),
  type: import("apache-arrow").DataType,
) {
  return {
    type,
    nullValues: [null, undefined],
    ...(arrow.DataType.isDictionary(type) ? { dictionaryHashFunction: dictionaryKey } : {}),
  };
}

/**
 * Throws if the values of dictionary column `name`, merged from both result
 * sets, need an index its index type cannot hold.
 */
function checkDictionaryIndices(
  arrow: typeof import("apache-arrow"),
  name: string,
  type: import("apache-arrow").DataType,
  column: import("apache-arrow").Vector,
) {
  if (!arrow.DataType.isDictionary(type)) {
    return;
  }
  const { bitWidth, isSigned } = type.indices;
  const maxIndex = 2 ** (isSigned ? bitWidth - 1 : bitWidth) - 1;
  const size = column.data[0]?.dictionary?.length ?? 0;
  if (size - 1 > maxIndex) {
    throw new Error(
      `SIEReranker: column "${name}" has ${size} distinct values after merging, ` +
        `more than its ${type.indices} dictionary index can address`,
    );
  }
}

/**
 * Whether `type` stores a 64-bit integer that Arrow's `get()` returns as a
 * JS number of milliseconds: timestamps and millisecond dates. Read and
 * written back through that number, a microsecond or nanosecond timestamp
 * loses precision (or fails to convert), so these values are copied from
 * the stored integers instead.
 */
function storesInt64Time(
  arrow: typeof import("apache-arrow"),
  type: import("apache-arrow").DataType,
) {
  return (
    arrow.DataType.isTimestamp(type) ||
    (arrow.DataType.isDate(type) && type.unit === arrow.DateUnit.MILLISECOND)
  );
}

/** The 64-bit integer stored for row `index` of `vector`. */
function storedInt64(vector: import("apache-arrow").Vector, index: number): bigint {
  let at = index;
  for (const data of vector.data) {
    if (at < data.length) {
      return (data.values as BigInt64Array)[at] as bigint;
    }
    at -= data.length;
  }
  throw new RangeError(`row ${index} is out of range`);
}

/**
 * Cross-encoder reranker using SIE for LanceDB hybrid search.
 *
 * Implements LanceDB's Reranker interface. Plugs into hybrid search
 * pipelines via `.rerank()`.
 *
 * @example
 * ```typescript
 * import { SIEReranker } from "@superlinked/sie-lancedb";
 *
 * const reranker = new SIEReranker({
 *   model: "jinaai/jina-reranker-v2-base-multilingual",
 * });
 *
 * const results = await table
 *   .search("query", { queryType: "hybrid" })
 *   .rerank(reranker)
 *   .limit(10)
 *   .toArray();
 * ```
 */
export class SIEReranker {
  private readonly model: string;
  private readonly column: string;
  private readonly baseUrl: string;
  private readonly clientOptions: SIEClientOptions;
  private _client: SIEClient | undefined;

  constructor(options: SIERerankerOptions = {}) {
    const {
      baseUrl = "http://localhost:8080",
      model = "jinaai/jina-reranker-v2-base-multilingual",
      column = "text",
      client,
      gpu,
      timeout = 180_000,
    } = options;

    this.baseUrl = baseUrl;
    this.model = model;
    this.column = column;
    this._client = client;
    this.clientOptions = { timeout, gpu };
  }

  private get client(): SIEClient {
    if (!this._client) {
      this._client = new SIEClient(this.baseUrl, this.clientOptions);
    }
    return this._client;
  }

  /**
   * Rerank hybrid search results (vector + FTS).
   *
   * This is the method LanceDB calls during `.rerank()`. It scores all
   * rows against the query using SIE's cross-encoder and returns a
   * RecordBatch with `_relevance_score` added, sorted by that score
   * (highest first). LanceDB keeps the rows in the order returned here and
   * cuts them to the query's limit. Every column keeps its type. A row the
   * reply leaves unscored gets a null `_relevance_score` and ranks after
   * every scored row; rows with equal scores keep their merge order.
   */
  async rerankHybrid(
    query: string,
    vecResults: import("apache-arrow").RecordBatch,
    ftsResults: import("apache-arrow").RecordBatch,
  ): Promise<import("apache-arrow").RecordBatch> {
    const arrow = lanceArrow();

    // Merge vector and FTS results, deduplicating by _rowid. An input
    // _relevance_score column is replaced by the one computed here.
    const merged = this.mergeResults(vecResults, ftsResults);
    const fields = merged.fields.filter((field) => field.name !== "_relevance_score");
    const { rows } = merged;
    // With no rows nothing is scored, and LanceDB passes batches without the
    // table's columns when neither sub-query matched.
    if (rows.length > 0 && !merged.fields.some((field) => field.name === this.column)) {
      throw new Error(`SIEReranker: the search results have no column "${this.column}" to score`);
    }

    const scores: Array<number | null> = rows.map(() => null);
    if (rows.length > 0) {
      const items = rows.map(({ batch, index }, idx) => ({
        id: String(idx),
        text: String(batch.getChild(this.column)?.get(index)),
      }));
      const scoreResult: ScoreResult = await this.client.score(this.model, { text: query }, items);

      // Map each entry back to its row by itemId, which echoes the id sent
      // for that row. An entry whose score is not a finite float32 is
      // skipped, and its row stays unscored.
      const positions = new Map(items.map((item, idx) => [item.id, idx]));
      for (const entry of scoreResult.scores) {
        const score = float32Score(entry.score);
        const idx = positions.get(entry.itemId);
        if (idx !== undefined && score !== undefined) {
          scores[idx] = Math.fround(score);
        }
      }
    }

    // Highest score first, unscored rows last; the sort is stable, so equal
    // scores keep their merge order.
    const order = rows.map((_, idx) => idx);
    order.sort((a, b) => {
      const left = scores[a] ?? null;
      const right = scores[b] ?? null;
      if (left === null || right === null) {
        return (left === null ? 1 : 0) - (right === null ? 1 : 0);
      }
      return right - left;
    });

    // Rebuild each column with a builder of its own type, so no type is
    // inferred from values.
    const columns = fields.map((field) => {
      const builder = arrow.makeBuilder(builderOptions(arrow, field.type));
      const exact = storesInt64Time(arrow, field.type);
      const stored = new Map<number, bigint>();
      order.forEach((idx, position) => {
        const { batch, index } = rows[idx] as RowSource;
        const child = batch.getChild(field.name);
        if (exact) {
          // Never read through get(), which converts to a JS number; a valid
          // cell gets a placeholder, and its stored integer is written below.
          const valid = child?.isValid(index) ?? false;
          if (valid && child) {
            stored.set(position, storedInt64(child, index));
          }
          builder.append(valid ? 0 : null);
        } else {
          builder.append(plainValue(arrow, child?.get(index) ?? null, field.type));
        }
      });
      const column = builder.finish().toVector();
      checkDictionaryIndices(arrow, field.name, field.type, column);
      const values = column.data[0]?.values as BigInt64Array | undefined;
      for (const [position, value] of stored) {
        (values as BigInt64Array)[position] = value;
      }
      return column;
    });
    const scoreBuilder = arrow.makeBuilder({ type: new arrow.Float32(), nullValues: [null] });
    for (const idx of order) {
      scoreBuilder.append(scores[idx] ?? null);
    }
    columns.push(scoreBuilder.finish().toVector());

    const schema = new arrow.Schema([
      ...fields.map(
        (field) => new arrow.Field(field.name, field.type, field.nullable, field.metadata),
      ),
      new arrow.Field("_relevance_score", new arrow.Float32(), true),
    ]);
    const data = arrow.makeData({
      type: new arrow.Struct(schema.fields),
      length: order.length,
      nullCount: 0,
      children: columns.map((column) => column.data[0] as import("apache-arrow").Data),
    });
    return new arrow.RecordBatch(schema, data);
  }

  /**
   * Merge vector and FTS result batches, deduplicating by _rowid.
   * Rows from vecResults take priority for duplicate _rowid values.
   *
   * Returns the merged fields (vector fields first, then any only the FTS
   * results have; nullable when either side allows null or lacks the field)
   * and the source of each merged row, in merge order.
   */
  private mergeResults(
    vecResults: import("apache-arrow").RecordBatch,
    ftsResults: import("apache-arrow").RecordBatch,
  ): { fields: import("apache-arrow").Field[]; rows: RowSource[] } {
    // Collect all unique fields from both batches
    const vecFields = new Map(vecResults.schema.fields.map((field) => [field.name, field]));
    const ftsFields = new Map(ftsResults.schema.fields.map((field) => [field.name, field]));
    const fields = [
      ...vecResults.schema.fields,
      ...ftsResults.schema.fields.filter((field) => !vecFields.has(field.name)),
    ].map((field) => {
      const vec = vecFields.get(field.name);
      const fts = ftsFields.get(field.name);
      return vec && fts && !vec.nullable && !fts.nullable ? field : field.clone({ nullable: true });
    });

    // Track seen _rowid values for deduplication, keyed by their exact
    // integer value (a row id can exceed 2^53)
    const rowIdKey = (rid: unknown): bigint | null =>
      rid == null ? null : typeof rid === "bigint" ? rid : BigInt(rid as number);
    const seenRowIds = new Set<bigint>();
    const rows: RowSource[] = [];

    // Add vector results first (priority)
    const vecRowId = vecResults.getChild("_rowid");
    for (let i = 0; i < vecResults.numRows; i++) {
      const ridKey = rowIdKey(vecRowId?.get(i));
      if (ridKey != null) {
        seenRowIds.add(ridKey);
      }
      rows.push({ batch: vecResults, index: i });
    }

    // Add FTS results, skipping duplicates
    const ftsRowId = ftsResults.getChild("_rowid");
    for (let i = 0; i < ftsResults.numRows; i++) {
      const ridKey = rowIdKey(ftsRowId?.get(i));
      if (ridKey != null && seenRowIds.has(ridKey)) {
        continue;
      }
      if (ridKey != null) {
        seenRowIds.add(ridKey);
      }
      rows.push({ batch: ftsResults, index: i });
    }

    return { fields, rows };
  }

  async close(): Promise<void> {
    if (this._client) {
      await this._client.close();
    }
  }
}
