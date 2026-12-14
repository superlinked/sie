/**
 * Text taken from a server, a caller or the environment, made safe to put in a
 * message or warning.
 */

/** The most characters (code points) `safeLabel` keeps. */
const MAX_LABEL_LENGTH = 512;

/**
 * Whether `code` is a control character, a line or paragraph separator, or a
 * bidi or format character that can reorder or hide the text around it.
 */
function isUnsafe(code: number): boolean {
  return (
    code < 0x20 ||
    (code >= 0x7f && code <= 0x9f) ||
    code === 0x061c ||
    (code >= 0x200b && code <= 0x200f) ||
    code === 0x2028 ||
    code === 0x2029 ||
    (code >= 0x202a && code <= 0x202e) ||
    (code >= 0x2066 && code <= 0x2069) ||
    code === 0xfeff
  );
}

/**
 * `value` without C0 and C1 control characters, the Unicode line and paragraph
 * separators, or bidi and format characters, and at most `MAX_LABEL_LENGTH`
 * characters long, for a name or id in a message or warning.
 */
export function safeLabel(value: string): string {
  return [...value]
    .filter((character) => !isUnsafe(character.codePointAt(0) ?? 0))
    .slice(0, MAX_LABEL_LENGTH)
    .join("");
}
