// node chat.mjs "your message"
import { createOpenAICompatible } from "@ai-sdk/openai-compatible";
import { streamText } from "ai";
import { guardModel } from "./guard-model.mjs";

const provider = createOpenAICompatible({
  name: "chat",
  baseURL: process.env.CHAT_BASE_URL ?? "http://127.0.0.1:9000/v1",
  apiKey: process.env.CHAT_API_KEY ?? "local",
});
const model = guardModel(provider(process.env.CHAT_MODEL ?? "stand-in"));

const { textStream, finishReason } = streamText({
  model,
  prompt: process.argv.slice(2).join(" ") || "What are your opening hours?",
});
for await (const text of textStream) process.stdout.write(text);
console.log(`\n(${await finishReason})`);
