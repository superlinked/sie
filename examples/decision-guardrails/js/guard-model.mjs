// Put the policy check around any language model of the Vercel AI SDK.
import { simulateStreamingMiddleware, wrapLanguageModel } from "ai";
import { PolicyCheck } from "./policy-check.mjs";

const REMOVED = "[This message was removed.]";

// The parts are read as one text, so that a sentence cannot pass by being split. An answer is shown
// without a separator. For a user message, use a space: its parts can end in the middle of a sentence.
const contentText = (content, type, separator = "") =>
  content
    .filter((part) => part.type === type)
    .map((part) => part.text)
    .join(separator);

const refusal = ({ reason, message }) => ({
  content: [{ type: "text", text: message }],
  finishReason: { unified: "content-filter", raw: reason },
  usage: { inputTokens: {}, outputTokens: {} },
  warnings: [],
});

export function guardModel(model, policyCheck = new PolicyCheck()) {
  const policies = {
    specificationVersion: "v4",
    wrapGenerate: async ({ model: chatModel, params }) => {
      // An app sends the whole chat with every turn, also a message that was stopped earlier.
      const verdicts = await Promise.all(
        params.prompt.map(({ role, content }) =>
          role === "user" ? policyCheck.check(contentText(content, "text", " "), "input") : { allowed: true },
        ),
      );
      const newest = params.prompt.findLastIndex(({ role }) => role === "user");
      const stop = verdicts.find(({ reason }) => reason === "unavailable") ?? verdicts[newest];
      if (stop && !stop.allowed) return refusal(stop);
      // The chat model gets a placeholder for an earlier message that was stopped, so that the chat can go on.
      const prompt = params.prompt.map((message, index) =>
        verdicts[index].allowed ? message : { ...message, content: [{ type: "text", text: REMOVED }] },
      );
      const result = await chatModel.doGenerate({ ...params, prompt });
      for (const type of ["text", "reasoning"]) {
        const verdict = await policyCheck.check(contentText(result.content, type), "output");
        if (!verdict.allowed) return { ...refusal(verdict), usage: result.usage };
      }
      return result;
    },
  };
  // A streamed answer is made whole first, checked, and then sent in one piece.
  return wrapLanguageModel({ model, middleware: [simulateStreamingMiddleware(), policies] });
}
