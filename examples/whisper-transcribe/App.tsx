import { cleanup, mount, Picker, Scroll, signal, Text, View } from "nsh";
import { Window } from "nsh/desktop";
import { LlmRuntime, WhisperSession, type TranscriptSegment } from "nsh-llm";

const DEFAULT_MODEL_PATH = "${pluginDir}/models/ggml-base.bin";
const DEFAULT_AUDIO_PATH = "${pluginDir}/audio/sample.wav";
const LANGUAGES = ["auto", "en", "zh"] as const;

function formatMs(ms: number): string {
  const totalSec = Math.max(0, ms) / 1000;
  const mins = Math.floor(totalSec / 60);
  const secs = (totalSec % 60).toFixed(2).padStart(5, "0");
  return `${String(mins).padStart(2, "0")}:${secs}`;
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
  const language = signal<string>("auto");
  const busy = signal(false);
  const status = signal("Idle — load a local GGML Whisper model to begin");
  const sessionSummary = signal("No Whisper session loaded");
  const transcriptText = signal("");
  const segments = signal<TranscriptSegment[]>([]);

  let activeWhisper: WhisperSession | null = null;

  const replaceWhisper = (next: WhisperSession | null) => {
    const prev = activeWhisper;
    activeWhisper = next;
    prev?.dispose();
  };

  cleanup(() => {
    replaceWhisper(null);
  });

  const ensureWhisper = async (): Promise<WhisperSession> => {
    if (activeWhisper) {
      return activeWhisper;
    }
    const session = await WhisperSession.loadFile(DEFAULT_MODEL_PATH, {
      provider: "auto",
      policy: "fallback",
    });
    replaceWhisper(session);
    sessionSummary.set(
      `provider=${session.activeProvider} multilingual=${String(session.isMultilingual)}`,
    );
    return session;
  };

  const loadModel = async () => {
    busy.set(true);
    status.set("Loading Whisper GGML model...");
    try {
      replaceWhisper(null);
      const session = await ensureWhisper();
      status.set(`Whisper ready on ${session.activeProvider}`);
    } catch (err) {
      status.set(`Load failed: ${formatError(err)}`);
    } finally {
      busy.set(false);
    }
  };

  const transcribeSandboxedFile = async () => {
    busy.set(true);
    status.set("Transcribing sandboxed audio file...");
    try {
      const session = await ensureWhisper();
      const result = await session.transcribeFile(DEFAULT_AUDIO_PATH, {
        language: language(),
        translate: false,
      });
      transcriptText.set(result.text || "(silence / no speech detected)");
      segments.set(result.segments);
      status.set(
        `Transcribed ${result.durationMs}ms · lang=${result.language ?? "unknown"} · provider=${result.activeProvider}`,
      );
    } catch (err) {
      status.set(`Transcribe failed: ${formatError(err)}`);
    } finally {
      busy.set(false);
    }
  };

  const pickAndTranscribeAudio = async () => {
    busy.set(true);
    status.set("Opening audio picker...");
    try {
      const picked = await Picker.pickFiles({
        filters: [{ name: "Audio (WAV / FLAC / OGG)", extensions: ["wav", "flac", "ogg"] }],
      });
      if (picked.length === 0) {
        status.set("Picker cancelled");
        return;
      }
      const entry = picked[0];
      if (entry.status !== "read" || !entry.file) {
        status.set(`Audio '${entry.name}' could not be read (${entry.status})`);
        return;
      }
      const session = await ensureWhisper();
      const bytes = new Uint8Array(await entry.file.arrayBuffer());
      const result = await session.transcribeBytes(bytes, {
        language: language(),
        translate: false,
      });
      transcriptText.set(result.text || "(silence / no speech detected)");
      segments.set(result.segments);
      status.set(
        `Transcribed '${entry.name}' (${result.durationMs}ms) · lang=${result.language ?? "unknown"}`,
      );
    } catch (err) {
      status.set(`Picker transcribe failed: ${formatError(err)}`);
    } finally {
      busy.set(false);
    }
  };

  const transcribeTestPcm = async () => {
    busy.set(true);
    status.set("Transcribing 1s 16kHz PCM buffer...");
    try {
      const session = await ensureWhisper();
      const pcm = new Array<number>(16_000).fill(0);
      const result = await session.transcribePcm(pcm, 16_000, 1, {
        language: language(),
        noTimestamps: true,
      });
      transcriptText.set(result.text || "(silence / no speech detected)");
      segments.set(result.segments);
      status.set(`PCM transcribed ${result.durationMs}ms on ${result.activeProvider}`);
    } catch (err) {
      status.set(`PCM transcribe failed: ${formatError(err)}`);
    } finally {
      busy.set(false);
    }
  };

  return (
    <Scroll class="flex-1 bg-background">
      <View class="p-6 gap-4">
        <Text class="text-2xl font-semibold text-foreground">Offline Whisper Transcription</Text>
        <Text class="text-sm text-muted-foreground">
          {`Host: ${caps.os}/${caps.arch} · Compiled EPs: ${caps.whisperCompiledEps.join(", ")}`}
        </Text>
        <Text class="text-xs text-muted-foreground">
          {`Model: ${DEFAULT_MODEL_PATH} · Audio: ${DEFAULT_AUDIO_PATH}`}
        </Text>

        <View class="gap-2">
          <Text class="text-sm font-medium text-foreground">{`Language: ${language()}`}</Text>
          <View class="flex-row gap-2">
            {LANGUAGES.map((lang) => (
              <ActionButton label={`Lang: ${lang}`} disabled={busy()} onPress={() => language.set(lang)} />
            ))}
          </View>
        </View>

        <View class="flex-row gap-3">
          <ActionButton label="Load Model" disabled={busy()} onPress={() => void loadModel()} />
          <ActionButton
            label="Transcribe File"
            primary
            disabled={busy()}
            onPress={() => void transcribeSandboxedFile()}
          />
          <ActionButton
            label="Pick Audio"
            disabled={busy()}
            onPress={() => void pickAndTranscribeAudio()}
          />
          <ActionButton
            label="Transcribe PCM"
            disabled={busy()}
            onPress={() => void transcribeTestPcm()}
          />
        </View>

        <View class="gap-1 rounded-md border border-border bg-card p-4">
          <Text class="text-sm font-medium text-foreground">{status()}</Text>
          <Text class="text-xs text-muted-foreground">{sessionSummary()}</Text>
          <Text class="text-base text-foreground">{transcriptText()}</Text>
        </View>

        <View class="gap-2">
          {() =>
            segments().map((seg) => (
              <View class="rounded-md border border-border bg-card p-3 gap-1">
                <Text class="text-xs text-muted-foreground">
                  {`[${formatMs(seg.startMs)} -> ${formatMs(seg.endMs)}] noSpeech=${seg.noSpeechProb.toFixed(2)}`}
                </Text>
                <Text class="text-sm text-foreground">{seg.text}</Text>
              </View>
            ))
          }
        </View>
      </View>
    </Scroll>
  );
}

mount(() => (
  <Window id="main" title="nsh-llm Whisper Example" defaultSize={{ width: 760, height: 600 }}>
    {App}
  </Window>
));
