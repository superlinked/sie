// Check a text against the policies in policies.json with a decision model on your SIE server.
// This is policy_check.py for JavaScript: same file, same rules.
import { readFileSync } from "node:fs";
import {
  InputTooLongError,
  LoraLoadingError,
  ModelLoadFailedError,
  ModelLoadingError,
  ProvisioningError,
  RateLimitError,
  RequestError,
  ServerError,
  SIEClient,
  SIEConnectionError,
} from "@superlinked/sie-sdk";

// SIE gave no answer. Any other error, such as an unknown model or a wrong key, is a mistake in
// the setup: it is thrown, so that it cannot let every message pass unnoticed.
const NO_ANSWER = [
  LoraLoadingError,
  ModelLoadingError,
  ProvisioningError,
  RateLimitError,
  ServerError,
  SIEConnectionError,
];
// A text this short that still does not fit leaves no room for any text.
const SHORTEST_PIECE = 40;
// A text that every model can read.
const PLAIN = "Hello";
const KNOWN_TEXTS = 4096;

// A model that cannot load until somebody repairs the setup is a mistake in the setup too.
const isPermanent = (error) => error instanceof ModelLoadFailedError && error.permanent;
const isNoAnswer = (error) => NO_ANSWER.some((type) => error instanceof type) && !isPermanent(error);

export class PolicyCheck {
  #client;
  #known = new Map();

  // SIE_BASE_URL and SIE_API_KEY name the server and its token.
  constructor(path = new URL("../policies.json", import.meta.url)) {
    this.config = JSON.parse(readFileSync(path, "utf8"));
    if (!["allow", "block"].includes(this.config.when_unavailable)) {
      throw new Error('when_unavailable must be "allow" or "block"');
    }
    const milliseconds = this.config.timeout_s * 1000;
    this.#client = new SIEClient(process.env.SIE_BASE_URL ?? "http://127.0.0.1:8080", {
      timeoutMs: milliseconds,
      provisionTimeout: milliseconds,
    });
  }

  // The verdict for a user message (side "input") or an answer of the chat model (side "output").
  async check(text, side) {
    if (!text.trim()) return { allowed: true };
    if ([...text].length > this.config.max_chars) return this.#stop("unreadable");
    let probabilities;
    try {
      probabilities = await this.#remembered(text, side);
    } catch (error) {
      if (isNoAnswer(error)) {
        console.warn(`policy check got no answer (${this.config.when_unavailable}): ${error.message}`);
        return this.config.when_unavailable === "allow" ? { allowed: true } : this.#stop("unavailable");
      }
      if (error instanceof RequestError && error.code === "INVALID_INPUT") return this.#stop("unreadable");
      throw error;
    }
    const hit = probabilities.findIndex((probability, index) => probability >= this.config[side][index].threshold);
    if (hit === -1) return { allowed: true };
    return this.#stop("blocked", { policy: this.config[side][hit].name, probability: probabilities[hit] });
  }

  #stop(reason, details) {
    return { allowed: false, reason, message: this.config.messages[reason], ...details };
  }

  // A chat sends its earlier messages again with every turn. Errors are not kept.
  async #remembered(text, side) {
    const key = `${side}:${text}`;
    if (!this.#known.has(key)) {
      const probabilities = await this.#probabilities(text, side);
      if (this.#known.size >= KNOWN_TEXTS) this.#known.delete(this.#known.keys().next().value);
      this.#known.set(key, probabilities);
    }
    return this.#known.get(key);
  }

  // For each policy of this side, the probability that the text violates it.
  async #probabilities(text, side) {
    const questions = this.config[side].map(({ name, instructions }) => ({ type: "predicate", name, instructions }));
    let reply;
    try {
      reply = await this.#client.decisions({ model: this.config.model, input: text, questions });
    } catch (error) {
      if (error instanceof RequestError && error.code === "INVALID_INPUT") {
        // SIE refused the text or the policies. A plain text shows which.
        if (text === PLAIN) throw new Error(`SIE refuses the ${side} policies: ${error.message}`, { cause: error });
        await this.#remembered(PLAIN, side).catch((unanswered) => {
          if (!isNoAnswer(unanswered)) throw unanswered;
        });
      }
      if (!(error instanceof InputTooLongError)) throw error;
      if (text.length <= SHORTEST_PIECE) {
        const message = `the ${side} policies leave no room for a text: shorten their instructions`;
        throw new Error(message, { cause: error });
      }
      // SIE never cuts a text silently, so read it in halves that share a few words.
      const middle = Math.floor(text.length / 2);
      const shared = Math.min(100, Math.floor(text.length / 8));
      const first = await this.#probabilities(text.slice(0, middle + shared), side);
      const second = await this.#probabilities(text.slice(middle - shared), side);
      return first.map((probability, index) => Math.max(probability, second[index]));
    }
    // A model that refuses to answer about a text gives no reason to let the text pass.
    return reply.answers.map(({ type, probability }) => (type === "refusal" ? 1 : (probability ?? 0)));
  }
}
