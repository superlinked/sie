/**
 * Ids and names put into a request path. Same check as the Python SDK's
 * `path_segment` and `model_path`: what cannot be one path segment is refused
 * before a request is sent.
 */

/** Empty or made only of dots, which a URL parser or a proxy removes. */
const EMPTY_OR_DOTS = /^\.*$/;

/** `value`, such as a job, file or batch id or a pool name, encoded as one path segment. */
export function pathSegment(value: string, label: string): string {
  if (EMPTY_OR_DOTS.test(value) || /[^\x20-\x7e]|[/\\;]/.test(value)) {
    throw new TypeError(
      `${label} must not be empty, made only of dots, or hold '/', '\\', ';', a control character or a non-ASCII character`,
    );
  }
  return encodeURIComponent(value);
}

/** Whether a proxy that decodes `segment` once could read it as another path. */
function couldMove(segment: string): boolean {
  const decoded = segment.replace(/%([0-7][0-9a-f])/gi, (_escape, hex: string) =>
    String.fromCharCode(Number.parseInt(hex, 16)),
  );
  return (
    /[;\\\p{Cc}\p{Cs}]/u.test(decoded) ||
    decoded.split("/").some((part) => EMPTY_OR_DOTS.test(part))
  );
}

/** A model name, which may hold `/` as in `org/name`, encoded as one path segment. */
export function modelSegment(model: string): string {
  if (/[?#]/.test(model) || couldMove(model)) {
    throw new TypeError(
      "model name has an empty or dot-only segment, a ';', '?', '#', a backslash, a control character or a surrogate, and is not sent",
    );
  }
  return encodeURIComponent(model);
}
