import { expect, open, test } from "nsh/test";
import { LlmRuntime } from "nsh-llm";

test("indexes notes and ranks semantic matches offline", async () => {
  const caps = LlmRuntime.capabilities();
  const app = await open("./App.tsx", { platform: "linux" });
  await app.press("Build Index");
  await app.waitFor("text:Index ready", { timeout: 15000 });
  await app.press("Search Notes");
  await app.waitFor("text:Top match (0.99): hello world local", { timeout: 15000 });
  expect(
    caps.onnxCompiledEps.some((ep) => app.texts().includes(`Indexed 3 notes · dim=4 · provider=${ep}`)),
  ).toBe(true);

  await app.press("Query: rust onnx");
  await app.press("Search Notes");
  await app.waitFor("text:Top match (1.00): rust onnx local", { timeout: 15000 });
});
