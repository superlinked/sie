/**
 * The SDK classifies the gateway's answer to an input over the context window.
 *
 * The OpenAI-compatible routes send OpenAI's `context_length_exceeded` in the
 * body and the SIE code in `X-SIE-Error-Code`. The cases come from
 * `conformance/openai_generation/context_length_vectors.json`, which the
 * gateway replays as what it answers.
 */

import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import { InputTooLongError, RequestError } from "../src/errors.js";
import { handleError } from "../src/internal/parsing.js";

interface Case {
  name: string;
  status: number;
  headers: Record<string, string>;
  body: { error: { message: string } };
  sdk: { code: string; input_too_long: boolean };
}

const vectors = JSON.parse(
  readFileSync(
    fileURLToPath(
      new URL(
        "../../../conformance/openai_generation/context_length_vectors.json",
        import.meta.url,
      ),
    ),
    "utf8",
  ),
) as { cases: Case[] };

describe("context length vectors", () => {
  it.each(vectors.cases.map((c) => [c.name, c] as const))("%s", async (_name, c) => {
    const response = new Response(JSON.stringify(c.body), {
      status: c.status,
      headers: { "Content-Type": "application/json", ...c.headers },
    });

    const error = await handleError(response).catch((err: unknown) => err);

    expect(error).toBeInstanceOf(RequestError);
    expect((error as RequestError).code).toBe(c.sdk.code);
    expect((error as RequestError).statusCode).toBe(c.status);
    expect(error instanceof InputTooLongError).toBe(c.sdk.input_too_long);
    expect((error as RequestError).message).toBe(c.body.error.message);
  });
});
