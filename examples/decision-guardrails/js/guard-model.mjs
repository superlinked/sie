// Put the policy check around any language model of the Vercel AI SDK.
import { simulateStreamingMiddleware, wrapLanguageModel } from "ai";
import { PolicyCheck } from "./policy-check.mjs";

const REMOVED = "[This message was removed.]";

const messageText = ({ content }) =>
  content
    .filter((part) => part.type === "text")
    .map((part) => part.text)
    .join("\n");

const refusal = ({ reason, message }) => ({
  content: [{ type: "text", text: message }],
  finishReason: { unified: "content-filter", raw: reason },
  usage: { inputTokens: {}, outputTokens: {} },
  warnings: [],
});

export function guardModel(model, policyCheck = new PolicyCheck()) {
  // An app sends the whole chat with every turn, also a message that was stopped earlier.
  // The chat model gets a placeholder for it, so that the chat can go on.
  const removeStopped = async (message) => {
    if (message.role !== "user") return message;
    const { allowed } = await policyCheck.check(messageText(message), "input");
    return allowed ? message : { ...message, content: [{ type: "text", text: REMOVED }] };
  };

  const policies = {
    specificationVersion: "v4",
    transformParams: async ({ params }) => {
      const last = params.prompt.findLastIndex(({ role }) => role === "user");
      const prompt = await Promise.all(
        params.prompt.map((message, index) => (index === last ? message : removeStopped(message))),
      );
      return { ...params, prompt };
    },
    wrapGenerate: async ({ doGenerate, params }) => {
      const newest = params.prompt.findLast(({ role }) => role === "user");
      const asked = newest && (await policyCheck.check(messageText(newest), "input"));
      if (asked && !asked.allowed) return refusal(asked);
      const result = await doGenerate();
      for (const part of result.content) {
        if (part.type !== "text" && part.type !== "reasoning") continue;
        const answered = await policyCheck.check(part.text, "output");
        if (!answered.allowed) return { ...refusal(answered), usage: result.usage };
      }
      return result;
    },
  };
  // A streamed answer is made whole first, checked, and then sent in one piece.
  return wrapLanguageModel({ model, middleware: [simulateStreamingMiddleware(), policies] });
}
