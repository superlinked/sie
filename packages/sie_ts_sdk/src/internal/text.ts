/**
 * Text taken from a server, a caller or the environment, made safe to put in a
 * message or warning.
 */

/**
 * `value` without C0 and C1 control characters or the Unicode line and
 * paragraph separators, for a name or id in a message or warning.
 */
export function safeLabel(value: string): string {
  return [...value]
    .filter((character) => {
      const code = character.charCodeAt(0);
      return code >= 0x20 && !(code >= 0x7f && code <= 0x9f) && code !== 0x2028 && code !== 0x2029;
    })
    .join("");
}
