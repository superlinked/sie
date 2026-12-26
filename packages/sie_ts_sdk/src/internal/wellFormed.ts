/**
 * Request text without lone surrogates, such as the half of an emoji that
 * `slice()` leaves. They have no UTF-8 form, so a server refuses the body.
 * Each becomes U+FFFD, as `TextEncoder` writes it.
 */

import { ExtData } from "@msgpack/msgpack";

const LONE_SURROGATE = /\p{Surrogate}/gu;

/**
 * A copy of `value` with every string and key in it well-formed. Throws when
 * two keys of one object become the same key, because one value would be lost.
 */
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
  const members = Object.entries(value);
  const copy = Object.fromEntries(
    members.map(([key, member]) => [wellFormed(key), wellFormed(member)]),
  );
  if (Object.keys(copy).length < members.length) {
    throw new TypeError(
      "Two keys of one object differ only in lone surrogates, which no request can hold",
    );
  }
  return copy;
}

/** `value` as the text of a JSON request body. */
export function jsonText(value: unknown): string {
  const text = JSON.stringify(value);
  // JSON.stringify writes a surrogate as an escape only when it is alone.
  return text.includes("\\ud") ? JSON.stringify(wellFormed(JSON.parse(text))) : text;
}
