/**
 * Text taken from a server, a caller or the environment, made safe to put in a
 * message or warning.
 */

/** The most characters (code points) `safeLabel` keeps. */
const MAX_LABEL_LENGTH = 512;
/** The most characters (code points) `safeMessage` keeps. */
const MAX_MESSAGE_LENGTH = 2048;

/**
 * A control character, a line or paragraph separator, or a bidi or other
 * format character, which can add lines to a log or reorder or hide the text
 * around it.
 */
const UNSAFE = /[\p{Cc}\p{Cf}\p{Zl}\p{Zp}]/u;
/** The format characters, which have no width, so they are removed rather than replaced. */
const FORMAT = /\p{Cf}/u;

/**
 * `value` with each control character and line or paragraph separator
 * replaced by a space, bidi and other format characters removed, and at most
 * `MAX_LABEL_LENGTH` characters long, for a name or id in a message or warning.
 */
export function safeLabel(value: string): string {
  return withoutUnsafe(value, MAX_LABEL_LENGTH);
}

/**
 * `message` as `safeLabel` cleans a label, at most `MAX_MESSAGE_LENGTH`
 * characters long. Every SDK error passes its message through this, so text a
 * server sends cannot add lines to a log or reorder the text around it.
 */
export function safeMessage(message: unknown): string {
  return withoutUnsafe(
    typeof message === "string" ? message : String(message ?? ""),
    MAX_MESSAGE_LENGTH,
  );
}

function withoutUnsafe(value: string, maxLength: number): string {
  let kept = "";
  let count = 0;
  for (const character of value) {
    if (count >= maxLength) break;
    if (UNSAFE.test(character)) {
      if (FORMAT.test(character)) continue;
      kept += " ";
    } else {
      kept += character;
    }
    count += 1;
  }
  return kept;
}
