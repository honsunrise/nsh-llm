import { readFile } from "fs/promises";
import { mount, signal, Text, View } from "nsh";
import { Window } from "nsh/desktop";
import {
  EmbeddingSession,
  LlmRuntime,
  OnnxSession,
  WhisperSession,
} from "nsh-llm";
import { fileURLToPath } from "url";

function sandboxPath(rel: string): string {
  return fileURLToPath(new URL(`./sandbox/${rel}`, import.meta.url));
}

function outsidePath(rel: string): string {
  return fileURLToPath(new URL(`../outside/${rel}`, import.meta.url));
}

function f32ToLeBytes(values: number[]): Uint8Array {
  const buf = new ArrayBuffer(values.length * 4);
  const view = new DataView(buf);
  for (let i = 0; i < values.length; i += 1) {
    view.setFloat32(i * 4, values[i], true);
  }
  return new Uint8Array(buf);
}

function assert(cond: boolean, msg: string): asserts cond {
  if (!cond) {
    throw new Error(msg);
  }
}

function arraysEqual(a: number[], b: number[]): boolean {
  return a.length === b.length && a.every((v, i) => v === b[i]);
}

async function expectErrorCode(
  fn: () => Promise<unknown>,
  expectedCode: string,
  label: string,
): Promise<void> {
  let caught: (Error & { code?: string }) | undefined;
  try {
    await fn();
  } catch (err) {
    caught = err as Error & { code?: string };
  }
  assert(caught !== undefined, `${label}: expected rejection with ${expectedCode}`);
  assert(
    caught?.code === expectedCode,
    `${label}: expected code ${expectedCode}, got ${String(caught?.code)} (${caught?.message})`,
  );
}

async function runOnnxSuite(setLine: (v: string) => void): Promise<void> {
  try {
    const caps = LlmRuntime.capabilities();
    assert(caps.offlineOnly === true, "capabilities.offlineOnly must be true");
    assert(caps.onnxCompiledEps.includes("cpu"), "onnxCompiledEps must include cpu");
    assert(caps.whisperCompiledEps.includes("cpu"), "whisperCompiledEps must include cpu");
    await LlmRuntime.initOnnxRuntime(null);
    await LlmRuntime.initOnnxRuntime();

    const addBytes = await readFile(sandboxPath("add.onnx"));
    const session = await OnnxSession.loadBytes(addBytes);
    try {
      assert(caps.onnxCompiledEps.includes(session.activeProvider), "activeProvider must be compiled");
      const meta = session.metadata();
      assert(meta.activeProvider === session.activeProvider, "meta.activeProvider mismatch");
      assert(meta.requestedProvider === "auto", "meta.requestedProvider must be auto");
      assert(meta.producer === "nsh-onnx-test", "meta.producer mismatch");
      assert(meta.graphName === "add_graph", "meta.graphName mismatch");
      assert(meta.inputs.length === 2, "expected 2 inputs");
      assert(meta.outputs.length === 1, "expected 1 output");
      assert(meta.inputs[0].dtype === "f32", "input[0].dtype must be f32");
      assert(
        meta.inputs[0].dimensions.length === 2 &&
          meta.inputs[0].dimensions[0] === null &&
          meta.inputs[0].dimensions[1] === 3,
        "input[0].dimensions must be [null, 3]",
      );

      const out = await session.run({
        a: { dtype: "f32", shape: [2, 3], data: [1, 2, 3, 4, 5, 6] },
        b: {
          dtype: "f32",
          shape: [2, 3],
          bytes: f32ToLeBytes([10, 20, 30, -1, -2, -3]),
        },
      });
      assert(out.sum?.dtype === "f32", "output dtype must be f32");
      assert(arraysEqual(out.sum?.shape ?? [], [2, 3]), "output shape must be [2, 3]");
      const sum = out.sum?.data ?? [];
      assert(arraysEqual(sum, [11, 22, 33, 3, 3, 3]), `unexpected sum: ${sum.join(",")}`);
    } finally {
      session.dispose();
    }

    const fileSession = await OnnxSession.loadFile(sandboxPath("add.onnx"), {
      provider: "auto",
      policy: "fallback",
      intraOpThreads: 1,
      optimization: "all",
    });
    try {
      const fileOut = await fileSession.run({
        a: { dtype: "f32", shape: [1, 3], bytes: f32ToLeBytes([0.5, 1.5, 2.5]) },
        b: { dtype: "f32", shape: [1, 3], data: [1.5, 2.5, 3.5] },
      });
      const fileSum = fileOut.sum?.data ?? [];
      assert(arraysEqual(fileSum, [2, 4, 6]), `unexpected file sum: ${fileSum.join(",")}`);
    } finally {
      fileSession.dispose();
    }

    // Unsupported ONNX input dtype (UINT16) must reject with ERR_LLM_DTYPE_MISMATCH.
    const u16Bytes = await readFile(sandboxPath("identity_u16.onnx"));
    const u16Session = await OnnxSession.loadBytes(u16Bytes, { provider: "cpu" });
    try {
      await expectErrorCode(
        () =>
          u16Session.run({
            x: { dtype: "i32", shape: [1], data: [1] },
          }),
        "ERR_LLM_DTYPE_MISMATCH",
        "UINT16 unsupported input dtype",
      );
    } finally {
      u16Session.dispose();
    }

    setLine("onnx: PASS sum=11,22,33,3,3,3 file=2,4,6");
  } catch (err) {
    setLine(`onnx: FAIL ${err instanceof Error ? err.message : String(err)}`);
  }
}

async function runEmbeddingSuite(setLine: (v: string) => void): Promise<void> {
  try {
    const modelBytes = await readFile(sandboxPath("embed_dynamic.onnx"));
    const tokBytes = await readFile(sandboxPath("tokenizer.json"));

    const caps = LlmRuntime.capabilities();
    const session = await EmbeddingSession.loadBytes(modelBytes, tokBytes, {
      pooling: "mean",
      normalize: true,
      maxLength: 64,
    });
    let dimBefore: number | null;
    let dimAfter: number | null;
    let simSame = 0;
    let simDiff = 0;
    try {
      assert(caps.onnxCompiledEps.includes(session.activeProvider), "embedding activeProvider must be compiled");
      dimBefore = session.dimension;
      assert(dimBefore === null, `expected initial dynamic dimension null, got ${String(dimBefore)}`);

      const vec = await session.embedOne("hello world");
      dimAfter = session.dimension;
      assert(vec.length === 4, `expected len 4, got ${String(vec.length)}`);
      assert(dimAfter === 4, `expected updated dimension 4, got ${String(dimAfter)}`);

      const norm = Math.sqrt(vec.reduce((acc, v) => acc + v * v, 0));
      assert(Math.abs(norm - 1) < 1e-5, `expected unit L2 norm, got ${String(norm)}`);

      const batch = await session.embed(["hello world", "rust onnx"]);
      assert(batch.dimension === 4, "batch.dimension must be 4");
      assert(batch.activeProvider === session.activeProvider, "batch.activeProvider mismatch");
      assert(batch.embeddings.length === 2, "expected 2 batch embeddings");
      assert(arraysEqual(batch.tokenCounts, [4, 4]), "expected tokenCounts [4, 4]");

      simSame = LlmRuntime.cosineSimilarity(vec, batch.embeddings[0]);
      simDiff = LlmRuntime.cosineSimilarity(vec, batch.embeddings[1]);
      assert(Math.abs(simSame - 1) < 1e-5, `expected self-similarity ~1, got ${String(simSame)}`);
      assert(simDiff < simSame, `expected different text similarity < self similarity`);
    } finally {
      session.dispose();
    }

    const fileSession = await EmbeddingSession.loadFiles(
      sandboxPath("embed_dynamic.onnx"),
      sandboxPath("tokenizer.json"),
    );
    try {
      assert(fileSession.dimension === null, "fileSession initial dimension must be null");
      const v = await fileSession.embedOne("hello");
      assert(v.length === 4 && fileSession.dimension === 4, "fileSession embedOne dim must become 4");
    } finally {
      fileSession.dispose();
    }

    // Dynamic zero-dimension publishing across embedOne(), embed(), empty batch, and failed calls.
    const dynSeqBytes = await readFile(sandboxPath("embed_dyn_seq.onnx"));
    const bareTokBytes = await readFile(sandboxPath("bare_tokenizer.json"));
    const dynZeroSession = await EmbeddingSession.loadBytes(dynSeqBytes, bareTokBytes, {
      pooling: "none",
      normalize: false,
    });
    try {
      assert(dynZeroSession.dimension === null, "dynZeroSession initial dimension must be null");

      const v1 = await dynZeroSession.embedOne("hello");
      assert(v1.length === 1 && dynZeroSession.dimension === 1, "dim 1 expected after embedOne('hello')");

      const v0 = await dynZeroSession.embedOne("");
      assert(v0.length === 0 && dynZeroSession.dimension === 0, "dim 0 expected after embedOne('')");

      const emptyAfterZero = await dynZeroSession.embed([]);
      assert(
        emptyAfterZero.dimension === 0 && dynZeroSession.dimension === 0,
        "empty batch after dim 0 must keep dimension 0",
      );

      let mismatchFailed = false;
      try {
        await dynZeroSession.embed(["hello", ""]);
      } catch {
        mismatchFailed = true;
      }
      assert(mismatchFailed, "mixed-dim ['hello', ''] must reject");
      assert(dynZeroSession.dimension === 0, "failed embed must not overwrite cached dimension 0");

      const b2 = await dynZeroSession.embed(["hello world"]);
      assert(b2.dimension === 2 && dynZeroSession.dimension === 2, "dim 2 expected after ['hello world']");

      let mismatchAfter2 = false;
      try {
        await dynZeroSession.embed(["hello", "hello world"]);
      } catch {
        mismatchAfter2 = true;
      }
      assert(mismatchAfter2, "mixed-dim ['hello', 'hello world'] must reject");
      assert(dynZeroSession.dimension === 2, "failed embed must preserve cached dimension 2");

      const allEmpty = await dynZeroSession.embed(["", ""]);
      assert(
        allEmpty.dimension === 0 &&
          allEmpty.embeddings.length === 2 &&
          allEmpty.embeddings[0].length === 0 &&
          allEmpty.embeddings[1].length === 0 &&
          dynZeroSession.dimension === 0,
        "all-empty grouped batch must publish dimension 0",
      );
    } finally {
      dynZeroSession.dispose();
    }

    setLine(
      `embed: PASS dim=${String(dimBefore)}->${String(dimAfter)} sim=${simSame.toFixed(2)} diffOk=${String(simDiff < simSame)}`,
    );
  } catch (err) {
    setLine(`embed: FAIL ${err instanceof Error ? err.message : String(err)}`);
  }
}

async function runWhisperSuite(setLine: (v: string) => void): Promise<void> {
  try {
    const modelBytes = await readFile(sandboxPath("whisper_minimal.ggml"));
    const wavBytes = await readFile(sandboxPath("tone_48k_stereo.wav"));

    const session = await WhisperSession.loadBytes(modelBytes, { provider: "cpu" });
    try {
      assert(session.activeProvider === "cpu", "whisper activeProvider must be cpu");
      assert(session.isMultilingual === true, "whisper must be multilingual");

      const resBytes = await session.transcribeBytes(wavBytes, {
        language: "en",
        threads: 1,
        temperature: 0.0,
        suppressBlank: true,
      });
      assert(resBytes.durationMs === 1000, `expected 1000ms, got ${String(resBytes.durationMs)}`);
      assert(resBytes.activeProvider === "cpu", "resBytes.activeProvider must be cpu");
      assert(resBytes.language === "en", "resBytes.language must be en");
      for (const seg of resBytes.segments) {
        assert(
          seg.startMs >= 0 && seg.startMs <= seg.endMs && seg.endMs <= resBytes.durationMs,
          "invalid segment timestamps",
        );
      }

      const pcm = new Array<number>(16_000).fill(0);
      const resPcm = await session.transcribePcm(pcm, 16_000, 1, {
        language: "auto",
        noTimestamps: true,
      });
      assert(resPcm.durationMs === 1000, "resPcm.durationMs must be 1000");

      const resFile = await session.transcribeFile(sandboxPath("tone_48k_stereo.wav"), {
        language: "en",
      });
      assert(resFile.durationMs === 1000, "resFile.durationMs must be 1000");
    } finally {
      session.dispose();
    }

    const caps = LlmRuntime.capabilities();
    const fileSession = await WhisperSession.loadFile(sandboxPath("whisper_minimal.ggml"));
    try {
      assert(
        caps.whisperCompiledEps.includes(fileSession.activeProvider) && fileSession.isMultilingual === true,
        "fileSession check",
      );
    } finally {
      fileSession.dispose();
    }

    setLine("whisper: PASS durationMs=1000 provider=cpu");
  } catch (err) {
    setLine(`whisper: FAIL ${err instanceof Error ? err.message : String(err)}`);
  }
}

async function runSecuritySuite(setLine: (v: string) => void): Promise<void> {
  try {
    const addBytes = await readFile(sandboxPath("add.onnx"));
    const whisperBytes = await readFile(sandboxPath("whisper_minimal.ggml"));
    const secretOnnx = outsidePath("secret.onnx");

    const caps = LlmRuntime.capabilities();
    await expectErrorCode(
      () => OnnxSession.loadFile(secretOnnx),
      "ERR_ACCESS_DENIED",
      "onnx outside",
    );
    if (caps.os !== "windows") {
      await expectErrorCode(
        () => OnnxSession.loadFile(sandboxPath("escape_link.onnx")),
        "ERR_ACCESS_DENIED",
        "onnx symlink escape",
      );
    }
    await expectErrorCode(
      () => EmbeddingSession.loadFiles(secretOnnx, sandboxPath("tokenizer.json")),
      "ERR_ACCESS_DENIED",
      "embed outside",
    );
    await expectErrorCode(
      () => WhisperSession.loadFile(secretOnnx),
      "ERR_ACCESS_DENIED",
      "whisper outside",
    );

    const whisper = await WhisperSession.loadBytes(whisperBytes);
    try {
      await expectErrorCode(
        () => whisper.transcribeFile(outsidePath("secret.wav")),
        "ERR_ACCESS_DENIED",
        "transcribe outside",
      );
      await expectErrorCode(
        () => whisper.transcribeFile("https://example.com/audio.wav"),
        "ERR_LLM_OFFLINE_ONLY",
        "transcribe url",
      );
    } finally {
      whisper.dispose();
    }

    await expectErrorCode(
      () => OnnxSession.loadFile("https://example.com/model.onnx"),
      "ERR_LLM_OFFLINE_ONLY",
      "onnx url",
    );
    await expectErrorCode(
      () => EmbeddingSession.loadFiles("http://example.com/model.onnx", sandboxPath("tokenizer.json")),
      "ERR_LLM_OFFLINE_ONLY",
      "embed url",
    );
    await expectErrorCode(
      () => WhisperSession.loadFile("https://example.com/ggml.bin"),
      "ERR_LLM_OFFLINE_ONLY",
      "whisper url",
    );

    await expectErrorCode(
      () => OnnxSession.loadBytes(addBytes, { provider: "vulkan", policy: "strict" }),
      "ERR_LLM_ACCELERATOR_UNAVAILABLE",
      "onnx strict vulkan",
    );
    await expectErrorCode(
      () => WhisperSession.loadBytes(whisperBytes, { provider: "directml", policy: "strict" }),
      "ERR_LLM_ACCELERATOR_UNAVAILABLE",
      "whisper strict directml",
    );

    const onnxFallback = await OnnxSession.loadBytes(addBytes, {
      provider: "vulkan",
      policy: "fallback",
    });
    try {
      assert(onnxFallback.activeProvider === "cpu", "onnx fallback must be cpu");
      assert(
        onnxFallback.metadata().requestedProvider === "vulkan",
        "onnx fallback requestedProvider must be vulkan",
      );
    } finally {
      onnxFallback.dispose();
    }

    const whisperFallback = await WhisperSession.loadBytes(whisperBytes, {
      provider: "directml",
      policy: "fallback",
    });
    try {
      assert(whisperFallback.activeProvider === "cpu", "whisper fallback must be cpu");
    } finally {
      whisperFallback.dispose();
    }

    setLine("security: PASS sandbox=ERR_ACCESS_DENIED offline=ERR_LLM_OFFLINE_ONLY strict=ERR_LLM_ACCELERATOR_UNAVAILABLE fallback=cpu");
  } catch (err) {
    setLine(`security: FAIL ${err instanceof Error ? err.message : String(err)}`);
  }
}

async function runLifecycleSuite(setLine: (v: string) => void): Promise<void> {
  try {
    const addBytes = await readFile(sandboxPath("add.onnx"));
    const embedBytes = await readFile(sandboxPath("embed_dynamic.onnx"));
    const tokBytes = await readFile(sandboxPath("tokenizer.json"));
    const whisperBytes = await readFile(sandboxPath("whisper_minimal.ggml"));

    const onnx = await OnnxSession.loadBytes(addBytes);
    onnx.dispose();

    let syncThrew = false;
    try {
      onnx.metadata();
    } catch {
      syncThrew = true;
    }
    assert(syncThrew, "onnx.metadata() after dispose must throw");

    let asyncRejected = false;
    try {
      await onnx.run({
        a: { dtype: "f32", shape: [1, 3], data: [1, 2, 3] },
        b: { dtype: "f32", shape: [1, 3], data: [4, 5, 6] },
      });
    } catch {
      asyncRejected = true;
    }
    assert(asyncRejected, "onnx.run() after dispose must reject");

    // In-flight inference followed immediately by dispose().
    const onnxInFlight = await OnnxSession.loadBytes(addBytes);
    const pending = onnxInFlight.run({
      a: { dtype: "f32", shape: [1, 3], data: [1, 2, 3] },
      b: { dtype: "f32", shape: [1, 3], data: [4, 5, 6] },
    });
    onnxInFlight.dispose();
    const inFlightOut = await pending;
    assert(arraysEqual(inFlightOut.sum?.data ?? [], [5, 7, 9]), "in-flight run should complete cleanly");

    let postInFlightRejected = false;
    try {
      await onnxInFlight.run({
        a: { dtype: "f32", shape: [1, 3], data: [1, 2, 3] },
        b: { dtype: "f32", shape: [1, 3], data: [4, 5, 6] },
      });
    } catch {
      postInFlightRejected = true;
    }
    assert(postInFlightRejected, "subsequent run after dispose must reject");

    const emb = await EmbeddingSession.loadBytes(embedBytes, tokBytes);
    emb.dispose();
    let embRejected = false;
    try {
      await emb.embedOne("hello");
    } catch {
      embRejected = true;
    }
    assert(embRejected, "emb.embedOne() after dispose must reject");

    const whisper = await WhisperSession.loadBytes(whisperBytes);
    whisper.dispose();
    let whisperRejected = false;
    try {
      await whisper.transcribePcm(new Array<number>(16_000).fill(0), 16_000, 1);
    } catch {
      whisperRejected = true;
    }
    assert(whisperRejected, "whisper.transcribePcm() after dispose must reject");

    setLine("lifecycle: PASS disposed=rejected inFlight=ok");
  } catch (err) {
    setLine(`lifecycle: FAIL ${err instanceof Error ? err.message : String(err)}`);
  }
}

function App() {
  const onnxLine = signal("onnx: idle");
  const embedLine = signal("embed: idle");
  const whisperLine = signal("whisper: idle");
  const securityLine = signal("security: idle");
  const lifecycleLine = signal("lifecycle: idle");

  return (
    <View style={{ flex: 1 }}>
      <View onPress={() => void runOnnxSuite((v) => onnxLine.set(v))}>
        <Text>Run ONNX</Text>
      </View>
      <View onPress={() => void runEmbeddingSuite((v) => embedLine.set(v))}>
        <Text>Run Embedding</Text>
      </View>
      <View onPress={() => void runWhisperSuite((v) => whisperLine.set(v))}>
        <Text>Run Whisper</Text>
      </View>
      <View onPress={() => void runSecuritySuite((v) => securityLine.set(v))}>
        <Text>Run Security</Text>
      </View>
      <View onPress={() => void runLifecycleSuite((v) => lifecycleLine.set(v))}>
        <Text>Run Lifecycle</Text>
      </View>
      <Text testID="onnx">{onnxLine()}</Text>
      <Text testID="embed">{embedLine()}</Text>
      <Text testID="whisper">{whisperLine()}</Text>
      <Text testID="security">{securityLine()}</Text>
      <Text testID="lifecycle">{lifecycleLine()}</Text>
    </View>
  );
}

mount(() => <Window id="main">{App}</Window>);
