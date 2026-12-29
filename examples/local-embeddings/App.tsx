import { cleanup, mount, Scroll, signal, Text, View } from "nsh";
import { Window } from "nsh/desktop";
import { EmbeddingSession, LlmRuntime } from "nsh-llm";

const DEFAULT_MODEL_PATH = "${pluginDir}/models/embed.onnx";
const DEFAULT_TOKENIZER_PATH = "${pluginDir}/models/tokenizer.json";

const SAMPLE_NOTES = [
  "hello world local",
  "rust onnx local",
  "hello rust",
];

const SAMPLE_QUERIES = ["hello world", "rust onnx", "local"] as const;

interface IndexedNote {
  text: string;
  tokens: number;
  vector: number[];
}

interface SearchHit {
  text: string;
  score: number;
  tokens: number;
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
  const query = signal<string>(SAMPLE_QUERIES[0]);
  const busy = signal(false);
  const status = signal("Idle — index notes to start offline semantic search");
  const indexSummary = signal("Index: empty");
  const results = signal<SearchHit[]>([]);

  let activeEmbedder: EmbeddingSession | null = null;
  let indexedNotes: IndexedNote[] = [];

  const replaceEmbedder = (next: EmbeddingSession | null) => {
    const prev = activeEmbedder;
    activeEmbedder = next;
    prev?.dispose();
  };

  cleanup(() => {
    replaceEmbedder(null);
  });

  const ensureIndex = async (): Promise<EmbeddingSession> => {
    if (activeEmbedder && indexedNotes.length > 0) {
      return activeEmbedder;
    }
    await LlmRuntime.initOnnxRuntime();
    const embedder = await EmbeddingSession.loadFiles(DEFAULT_MODEL_PATH, DEFAULT_TOKENIZER_PATH, {
      provider: "auto",
      policy: "fallback",
      pooling: "mean",
      normalize: true,
      maxLength: 256,
    });
    replaceEmbedder(embedder);

    const batch = await embedder.embed(SAMPLE_NOTES);
    indexedNotes = SAMPLE_NOTES.map((text, idx) => ({
      text,
      tokens: batch.tokenCounts[idx] ?? 0,
      vector: batch.embeddings[idx] ?? [],
    }));
    indexSummary.set(
      `Indexed ${indexedNotes.length} notes · dim=${String(embedder.dimension)} · provider=${batch.activeProvider}`,
    );
    return embedder;
  };

  const buildIndex = async () => {
    busy.set(true);
    status.set("Loading embedding model and indexing notes...");
    try {
      indexedNotes = [];
      await ensureIndex();
      status.set("Index ready");
    } catch (err) {
      status.set(`Index failed: ${formatError(err)}`);
    } finally {
      busy.set(false);
    }
  };

  const runSearch = async () => {
    const trimmed = query().trim();
    if (!trimmed) {
      status.set("Select a search query first");
      return;
    }
    busy.set(true);
    status.set("Embedding query...");
    try {
      const embedder = await ensureIndex();
      const queryVec = await embedder.embedOne(trimmed);
      const ranked: SearchHit[] = indexedNotes
        .map((note) => ({
          text: note.text,
          tokens: note.tokens,
          score: LlmRuntime.cosineSimilarity(queryVec, note.vector),
        }))
        .sort((a, b) => b.score - a.score);
      results.set(ranked);
      const top = ranked[0];
      status.set(top ? `Top match (${top.score.toFixed(2)}): ${top.text}` : "No indexed notes");
    } catch (err) {
      status.set(`Search failed: ${formatError(err)}`);
    } finally {
      busy.set(false);
    }
  };

  return (
    <Scroll class="flex-1 bg-background">
      <View class="p-6 gap-4">
        <Text class="text-2xl font-semibold text-foreground">Local Offline Semantic Search</Text>
        <Text class="text-sm text-muted-foreground">
          {`Host: ${caps.os}/${caps.arch} · Compiled EPs: ${caps.onnxCompiledEps.join(", ")}`}
        </Text>
        <Text class="text-xs text-muted-foreground">
          {`Model: ${DEFAULT_MODEL_PATH} · Tokenizer: ${DEFAULT_TOKENIZER_PATH}`}
        </Text>

        <View class="gap-2">
          <Text class="text-sm font-medium text-foreground">{`Query: "${query()}"`}</Text>
          <View class="flex-row gap-2">
            {SAMPLE_QUERIES.map((q) => (
              <ActionButton label={`Query: ${q}`} disabled={busy()} onPress={() => query.set(q)} />
            ))}
          </View>
        </View>

        <View class="flex-row gap-3">
          <ActionButton label="Build Index" disabled={busy()} onPress={() => void buildIndex()} />
          <ActionButton
            label="Search Notes"
            primary
            disabled={busy()}
            onPress={() => void runSearch()}
          />
        </View>

        <View class="gap-1 rounded-md border border-border bg-card p-4">
          <Text class="text-sm font-medium text-foreground">{status()}</Text>
          <Text class="text-xs text-muted-foreground">{indexSummary()}</Text>
        </View>

        <View class="gap-2">
          {() =>
            results().map((hit, idx) => (
              <View class="rounded-md border border-border bg-card p-3 gap-1">
                <Text class="text-sm font-semibold text-foreground">
                  {`#${idx + 1} · score=${hit.score.toFixed(3)} · tokens=${hit.tokens}`}
                </Text>
                <Text class="text-sm text-muted-foreground">{hit.text}</Text>
              </View>
            ))
          }
        </View>
      </View>
    </Scroll>
  );
}

mount(() => (
  <Window id="main" title="nsh-llm Local Embeddings Example" defaultSize={{ width: 720, height: 600 }}>
    {App}
  </Window>
));
