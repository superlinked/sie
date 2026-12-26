/**
 * Request text without lone surrogates, such as the half of an emoji that
 * `slice()` leaves. They have no UTF-8 form, so a server refuses the body.
 * Each becomes U+FFFD, as `TextEncoder` writes it.
 */

import { ExtData } from "@msgpack/msgpack";

const LONE_SURROGATE = /\p{Surrogate}/gu;

/** A copy of `value` with every string and key in it well-formed. */
export function wellFormed(value: unknown): unknown {
  if (typeof value === "string") return value.replace(LONE_SURROGATE, "\uFFFD");
  if (Array.isArray(value)) return value.map(wellFormed);
  if (
    value === null ||
    typeof value !== "object" ||
    value instanceof Date ||
    value instanceof ExtData ||
    value instanceof ArrayBuffer ||
    ArrayBuffer.isView(value)
  ) {
    return value;
  }
  return Object.fromEntries(
    Object.entries(value).map(([key, member]) => [wellFormed(key), wellFormed(member)]),
  );
}

/** `value` as the text of a JSON request body. */
export function jsonText(value: unknown): string {
  // JSON.stringify writes a surrogate as an escape only when it is alone.
  return JSON.stringify(value).replace(/\\(?:ud[89a-f][0-9a-f]{2}|.)/g, (escaped) =>
    escaped.startsWith("\\ud") ? "\\ufffd" : escaped,
  );
}
