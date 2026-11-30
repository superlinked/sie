import { describe, expect, it } from "vitest";
import { parseEncodeResults } from "../src/internal/parsing.js";

describe("encode result truncation flag", () => {
  it("keeps truncated: true and omits the field otherwise", () => {
    const dense = { values: new Float32Array([0.5, 0.25]) };
    const [fits, cut, explicitFalse] = parseEncodeResults([
      { id: "fits", dense },
      { id: "cut", dense, truncated: true },
      { id: "false", dense, truncated: false },
    ]);

    expect(fits).not.toHaveProperty("truncated");
    expect(cut?.truncated).toBe(true);
    expect(explicitFalse).not.toHaveProperty("truncated");
  });
});
