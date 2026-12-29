import { expect, open, test } from "nsh/test";
import { LlmRuntime, OnnxSession } from "nsh-llm";

test("LlmRuntime capabilities, initOnnxRuntime, and cosineSimilarity in test VM", async () => {
  const caps = LlmRuntime.capabilities();
  expect(caps.offlineOnly).toBe(true);
  expect(caps.os.length > 0).toBe(true);
  expect(caps.arch.length > 0).toBe(true);
  expect(caps.onnxCompiledEps).toContain("cpu");
  expect(caps.whisperCompiledEps).toContain("cpu");

  await LlmRuntime.initOnnxRuntime(null);
  await LlmRuntime.initOnnxRuntime();

  const sim = LlmRuntime.cosineSimilarity([1, 0], [1, 0]);
  expect(Math.abs(sim - 1)).toBeLessThan(1e-5);

  let uriCode: string | undefined;
  try {
    await OnnxSession.loadFile("https://example.com/model.onnx");
  } catch (err) {
    uriCode = (err as { code?: string }).code;
  }
  expect(uriCode).toBe("ERR_LLM_OFFLINE_ONLY");
});

test("OnnxSession loadBytes, metadata, run (data + bytes), and loadFile inside sandbox", async () => {
  const app = await open("./App.tsx", { platform: "linux" });
  await app.press("Run ONNX");
  await app.waitFor("text:onnx: PASS sum=11,22,33,3,3,3 file=2,4,6", { timeout: 15000 });
});

test("EmbeddingSession loadBytes, loadFiles, dynamic dimension getter update, embed, and cosineSimilarity", async () => {
  const app = await open("./App.tsx", { platform: "linux" });
  await app.press("Run Embedding");
  await app.waitFor("text:embed: PASS dim=null->4 sim=1.00 diffOk=true", { timeout: 15000 });
});

test("WhisperSession loadBytes, loadFile, transcribeBytes (48kHz stereo), transcribePcm, and transcribeFile", async () => {
  const app = await open("./App.tsx", { platform: "linux" });
  await app.press("Run Whisper");
  await app.waitFor("text:whisper: PASS durationMs=1000 provider=cpu", { timeout: 30000 });
}, 60_000);

test("security: sandbox escapes, offline URIs, and strict vs fallback accelerator policies", async () => {
  const app = await open("./App.tsx", { platform: "linux" });
  await app.press("Run Security");
  await app.waitFor(
    "text:security: PASS sandbox=ERR_ACCESS_DENIED offline=ERR_LLM_OFFLINE_ONLY strict=ERR_LLM_ACCELERATOR_UNAVAILABLE fallback=cpu",
    { timeout: 15000 },
  );
});

test("lifecycle: post-dispose and concurrent-dispose calls reject cleanly without panicking", async () => {
  const app = await open("./App.tsx", { platform: "linux" });
  await app.press("Run Lifecycle");
  await app.waitFor("text:lifecycle: PASS disposed=rejected inFlight=ok", { timeout: 15000 });
});
