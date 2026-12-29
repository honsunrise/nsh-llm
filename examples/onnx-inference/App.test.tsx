import { expect, open, test } from "nsh/test";
import { LlmRuntime } from "nsh-llm";

test("loads sandboxed ONNX model and runs inference", async () => {
  const caps = LlmRuntime.capabilities();
  const app = await open("./App.tsx", { platform: "linux" });
  await app.press("Load File");
  await app.waitUntil(
    () => caps.onnxCompiledEps.some((ep) => app.texts().includes(`Loaded via ${ep}`)),
    { timeout: 15000 },
  );
  await app.press("Run Inference");
  await app.waitFor("text:sum (f32 [1x3]): [5, 7, 9]", { timeout: 15000 });
  expect(caps.onnxCompiledEps.some((ep) => app.texts().includes(`Inference complete on ${ep}`))).toBe(true);
});
