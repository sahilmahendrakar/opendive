import { generateText } from "ai";

try {
  if (!process.env.AI_GATEWAY_API_KEY?.trim()) throw new Error("Missing Gateway key");
  const { text } = await generateText({
    model: process.env.AI_GATEWAY_MODEL || "google/gemini-2.5-flash-lite",
    prompt: "Invent a new holiday and describe its traditions.",
  });
  if (!text.trim()) throw new Error("Empty Gateway response");
  console.log(text);
} catch {
  console.error("AI Gateway returned no usable text. Check the local API key and model access.");
  process.exitCode = 1;
}
