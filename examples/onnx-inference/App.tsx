import { cleanup, mount, Picker, Scroll, signal, Text, View } from "nsh";
import { Window } from "nsh/desktop";
import { LlmRuntime, OnnxSession } from "nsh-llm";

const DEFAULT_MODEL_PATH = "${pluginDir}/models/add.onnx";

interface VectorPreset {
  label: string;
  a: number[];
  b: number[];
}

const PRESETS: readonly VectorPreset[] = [
  { label: "Preset [1,2,3] + [4,5,6]", a: [1, 2, 3], b: [4, 5, 6] },
  { label: "Preset [10,20,30] + [-1,-2,-3]", a: [10, 20, 30], b: [-1, -2, -3] },
];

function f32ToLeBytes(values: number[]): Uint8Array {
  const buffer = new ArrayBuffer(values.length * 4);
  const view = new DataView(buffer);
  for (let i = 0; i < values.length; i += 1) {
    view.setFloat32(i * 4, values[i], true);
  }
  return new Uint8Array(buffer);
}

function formatError(err: unknown): string {
  if (err && typeof err === "object") {
    const code = "code" in err ? String((err as { code?: unknown }).code ?? "") : "";
    const message = "message" in err ? String((err as { message?: unknown }).message ?? err) : String(err);
    return code ? `[${code}] ${message}` : message;
  }
  return String(err);
}

function ActionButton(props: { label: string; disabled: boolean; primary?: boolean; onPress: () => void }) {
  const baseClass = props.primary
    ? "rounded-md bg-primary px-4 py-2 active:bg-primary/90"
    : "rounded-md border border-border bg-secondary px-4 py-2";
  const textClass = props.primary ? "text-primary-foreground" : "text-secondary-foreground";
  return (
    <View
      role="button"
      onPress={() => {
        if (!props.disabled) {
          props.onPress();
        }
      }}
      class={baseClass}
    >
      <Text class={textClass}>{props.label}</Text>
    </View>
  );
}

function App() {
  const caps = LlmRuntime.capabilities();
  const presetIndex = signal(0);
  const busy = signal(false);
  const status = signal("Idle — load a local ONNX model or pick a .onnx file");
  const metadataSummary = signal("No session loaded");
  const outputSummary = signal("No inference run yet");

  let activeSession: OnnxSession | null = null;

  const replaceSession = (next: OnnxSession | null) => {
    const prev = activeSession;
    activeSession = next;
    prev?.dispose();
  };

  cleanup(() => {
    replaceSession(null);
  });

  const publishSessionMetadata = (session: OnnxSession) => {
    const meta = session.metadata();
    const inputs = meta.inputs
      .map((t) => `${t.name}:${t.dtype}[${t.dimensions.map((d) => (d === null ? "dyn" : String(d))).join(",")}]`)
      .join(", ");
    const outputs = meta.outputs
      .map((t) => `${t.name}:${t.dtype}[${t.dimensions.map((d) => (d === null ? "dyn" : String(d))).join(",")}]`)
      .join(", ");
    metadataSummary.set(
      `provider=${meta.activeProvider} graph=${meta.graphName || "(unnamed)"} inputs=[${inputs}] outputs=[${outputs}]`,
    );
  };

  const loadFromSandbox = async () => {
    busy.set(true);
    status.set("Loading ONNX model...");
    try {
      await LlmRuntime.initOnnxRuntime();
      const session = await OnnxSession.loadFile(DEFAULT_MODEL_PATH, {
        provider: "auto",
        policy: "fallback",
        optimization: "all",
      });
      replaceSession(session);
      publishSessionMetadata(session);
      status.set(`Loaded via ${session.activeProvider}`);
    } catch (err) {
      status.set(`Load failed: ${formatError(err)}`);
    } finally {
      busy.set(false);
    }
  };

  const pickModelBytes = async () => {
    busy.set(true);
    status.set("Opening file picker...");
    try {
      const picked = await Picker.pickFiles({
        filters: [{ name: "ONNX Model", extensions: ["onnx"] }],
      });
      if (picked.length === 0) {
        status.set("Picker cancelled");
        return;
      }
      const entry = picked[0];
      if (entry.status !== "read" || !entry.file) {
        status.set(`File '${entry.name}' could not be read into memory (${entry.status})`);
        return;
      }
      await LlmRuntime.initOnnxRuntime();
      const bytes = new Uint8Array(await entry.file.arrayBuffer());
      const session = await OnnxSession.loadBytes(bytes, {
        provider: "auto",
        policy: "fallback",
      });
      replaceSession(session);
      publishSessionMetadata(session);
      status.set(`Loaded '${entry.name}' in memory via ${session.activeProvider}`);
    } catch (err) {
      status.set(`Picker load failed: ${formatError(err)}`);
    } finally {
      busy.set(false);
    }
  };

  const runInference = async () => {
    busy.set(true);
    try {
      if (!activeSession) {
        await LlmRuntime.initOnnxRuntime();
        const session = await OnnxSession.loadFile(DEFAULT_MODEL_PATH, {
          provider: "auto",
          policy: "fallback",
          optimization: "all",
        });
        replaceSession(session);
        publishSessionMetadata(session);
      }
      const session = activeSession;
      if (!session) {
        return;
      }

      const preset = PRESETS[presetIndex()] ?? PRESETS[0];
      // Demonstrates both numeric `data` arrays and little-endian `Uint8Array` `bytes`.
      const outputs = await session.run({
        a: { dtype: "f32", shape: [1, preset.a.length], data: preset.a },
        b: { dtype: "f32", shape: [1, preset.b.length], bytes: f32ToLeBytes(preset.b) },
      });

      const firstOutputName = Object.keys(outputs)[0];
      const tensor = firstOutputName ? outputs[firstOutputName] : undefined;
      if (!tensor) {
        outputSummary.set("Model returned no output tensors");
      } else {
        const rendered = tensor.data
          ? tensor.data.join(", ")
          : tensor.bytes
            ? `${tensor.bytes.length} raw bytes`
            : "(empty)";
        outputSummary.set(`${firstOutputName} (${tensor.dtype} [${tensor.shape.join("x")}]): [${rendered}]`);
      }
      status.set(`Inference complete on ${session.activeProvider}`);
    } catch (err) {
      outputSummary.set(`Error: ${formatError(err)}`);
      status.set("Inference failed");
    } finally {
      busy.set(false);
    }
  };

  return (
    <Scroll class="flex-1 bg-background">
      <View class="p-6 gap-4">
        <Text class="text-2xl font-semibold text-foreground">ONNX Runtime Offline Inference</Text>
        <Text class="text-sm text-muted-foreground">
          {`Host: ${caps.os}/${caps.arch} · Compiled EPs: ${caps.onnxCompiledEps.join(", ")} · Offline only: ${String(caps.offlineOnly)}`}
        </Text>
        <Text class="text-xs text-muted-foreground">{`Model path: ${DEFAULT_MODEL_PATH}`}</Text>

        <View class="flex-row gap-3">
          <ActionButton
            label="Load File"
            primary
            disabled={busy()}
            onPress={() => void loadFromSandbox()}
          />
          <ActionButton
            label="Pick .onnx File"
            disabled={busy()}
            onPress={() => void pickModelBytes()}
          />
        </View>

        <View class="gap-2">
          <Text class="text-sm font-medium text-foreground">
            {`Active Input: ${(PRESETS[presetIndex()] ?? PRESETS[0]).label}`}
          </Text>
          <View class="flex-row gap-3">
            {PRESETS.map((preset, idx) => (
              <ActionButton
                label={preset.label}
                disabled={busy()}
                onPress={() => presetIndex.set(idx)}
              />
            ))}
          </View>
        </View>

        <View class="flex-row">
          <ActionButton
            label="Run Inference"
            primary
            disabled={busy()}
            onPress={() => void runInference()}
          />
        </View>

        <View class="gap-1 rounded-md border border-border bg-card p-4">
          <Text class="text-sm font-medium text-foreground">{status()}</Text>
          <Text class="text-xs text-muted-foreground">{metadataSummary()}</Text>
          <Text class="text-base font-semibold text-foreground">{outputSummary()}</Text>
        </View>
      </View>
    </Scroll>
  );
}

mount(() => (
  <Window id="main" title="nsh-llm ONNX Example" defaultSize={{ width: 720, height: 560 }}>
    {App}
  </Window>
));
