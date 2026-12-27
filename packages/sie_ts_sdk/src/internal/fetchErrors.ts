/**
 * What a rejected `fetch`, or a rejected read of its body, says about the
 * connection.
 */

/** Error codes on a fetch failure's `cause` chain, including aggregated causes. */
export function fetchErrorCodes(error: unknown): string[] {
  const codes: string[] = [];
  let current: unknown = error;
  for (let depth = 0; depth < 5 && typeof current === "object" && current !== null; depth += 1) {
    const { code, errors, cause } = current as {
      code?: unknown;
      errors?: unknown;
      cause?: unknown;
    };
    if (typeof code === "string") codes.push(code);
    if (Array.isArray(errors)) {
      for (const inner of errors) {
        const innerCode = (inner as { code?: unknown } | null)?.code;
        if (typeof innerCode === "string") codes.push(innerCode);
      }
    }
    current = cause;
  }
  return codes;
}

/**
 * Whether every address refused the connection, so no byte of the request was
 * sent. A browser gives no code, so there this is always `false`.
 */
export function isConnectionRefused(error: unknown): boolean {
  const codes = fetchErrorCodes(error);
  return codes.length > 0 && codes.every((code) => code === "ECONNREFUSED");
}

/** A caught error's name and codes, which never quote a URL or a header value. */
export function describeFetchError(error: unknown): string {
  const name = error instanceof Error ? error.name : typeof error;
  const codes = fetchErrorCodes(error);
  return codes.length > 0 ? `${name} (${codes.join(", ")})` : name;
}
