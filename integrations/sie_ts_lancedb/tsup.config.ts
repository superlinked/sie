import { defineConfig } from "tsup";

export default defineConfig({
  entry: ["src/index.ts"],
  format: ["esm", "cjs"],
  dts: true,
  clean: true,
  splitting: false,
  sourcemap: true,
  // The reranker loads apache-arrow through createRequire(import.meta.url);
  // the shim gives import.meta.url a value in the CommonJS build too.
  shims: true,
  target: "node22",
  outDir: "dist",
});
