import { expect, open, test } from "nsh/test";
import { LlmRuntime } from "nsh-llm";

test("loads GGML Whisper model and transcribes WAV file and raw PCM offline", async () => {
  const caps = LlmRuntime.capabilities();
  const app = await open("./App.tsx", { platform: "linux" });
  await app.press("Load Model");
  await app.waitUntil(
    () => caps.whisperCompiledEps.some((ep) => app.texts().includes(`Whisper ready on ${ep}`)),
    { timeout: 15000 },
  );
  await app.press("Transcribe File");
  await app.waitUntil(
    () =>
      caps.whisperCompiledEps.some((ep) =>
        app.texts().includes(`Transcribed 1000ms · lang=en · provider=${ep}`),
      ),
    { timeout: 30000 },
  );
  await app.press("Transcribe PCM");
  await app.waitUntil(
    () => caps.whisperCompiledEps.some((ep) => app.texts().includes(`PCM transcribed 1000ms on ${ep}`)),
    { timeout: 30000 },
  );
  expect(caps.whisperCompiledEps.some((ep) => app.texts().includes(`provider=${ep} multilingual=true`))).toBe(
    true,
  );
}, 90_000);
