# Your-OWN-AI (Java Edition) — A Vector Database from Scratch + Local RAG

A fully working **vector database** built from scratch in **pure Java** (zero third-party libraries) with a web UI.
It implements **HNSW**, **KD-Tree** and **Brute Force** nearest-neighbour search side by side, plus a
**RAG (Retrieval-Augmented Generation) pipeline** powered by a local LLM through [Ollama](https://ollama.com).

> An educational project that shows how production vector databases such as Pinecone, Weaviate and Chroma
> work under the hood. This is the Java port of the original C++ implementation.

---

## What this project does

| Feature | Description |
| --- | --- |
| **3 search algorithms** | HNSW (production-grade), KD-Tree, Brute Force — run all three and compare their speed |
| **3 distance metrics** | Cosine, Euclidean and Manhattan distance |
| **16-D demo vectors** | 20 pre-loaded semantic vectors in 4 categories (CS, Math, Food, Sports) |
| **2-D PCA scatter plot** | Live visualisation of the semantic space — watch the clusters form |
| **Real document embedding** | Paste any text → Ollama embeds it with `nomic-embed-text` (768-D) |
| **RAG pipeline** | Ask questions about your documents → HNSW retrieves context → local LLM answers |
| **Full REST API** | Insert, delete, search, benchmark, HNSW graph info, document and RAG endpoints |
| **No dependencies** | Uses only the JDK: `com.sun.net.httpserver` for the server, `java.net.http` for Ollama |

---

## How it works

```
Your Text
    │
    ▼
Ollama (nomic-embed-text)          ← converts text to a 768-dimensional vector
    │
    ▼
HNSW Index (Java)                  ← indexes the vector in a multilayer graph
    │
    ▼
Semantic Search                    ← finds the nearest neighbours in vector space
    │
    ▼
Ollama (llama3.2)                  ← reads the retrieved chunks, generates an answer
    │
    ▼
Answer
```

**HNSW (Hierarchical Navigable Small World)** is the algorithm used by Pinecone, Weaviate, Chroma and Milvus.
It builds a multilayer graph where each layer is exponentially sparser than the one below. A search starts at the
top layer and zooms in, giving roughly O(log N) complexity instead of O(N) for brute force.

---

## Prerequisites

You need **3 things** installed:

| Tool | Version | Used for |
| --- | --- | --- |
| **JDK** (Java Development Kit) | **17 or newer** | compiling and running the server |
| **Git** | any | cloning the repository |
| **Ollama** | latest | running the local AI models (embeddings + LLM) |

*(Apache Maven is optional — the project builds with plain `javac` too.)*

**Minimum specs for Ollama:** 8 GB RAM recommended. The two models use about 3 GB together.

---

## Step-by-step setup

### Step 1 — Install a JDK (17+)

1. Download **Eclipse Temurin** (free) from <https://adoptium.net> — choose version 17 or 21 for your OS and run the installer.
   *(On Windows, tick the option **"Set JAVA_HOME"** / **"Add to PATH"** in the installer.)*
2. Open a **new** terminal (PowerShell, Terminal, bash) and verify **both** commands work:

```
java -version
javac -version
```

Both must print a version of 17 or higher. If `javac` is "not found", you installed a JRE instead of a JDK — install the JDK.

### Step 2 — Install Git

Download it from <https://git-scm.com/downloads>, install with the default settings, then verify:

```
git --version
```

### Step 3 — Install Ollama and download the models

1. Download Ollama from <https://ollama.com> and install it. It starts automatically in the background (system tray / menu bar).
2. Pull the two required models:

```
ollama pull nomic-embed-text
```

*(~274 MB — the embedding model)*

```
ollama pull llama3.2
```

*(~2 GB — the language model)*

3. Verify that both models are listed:

```
ollama list
```

If Ollama is not running, start it with `ollama serve`.

### Step 4 — Clone the repository

```
git clone https://github.com/Abbay1235/Your-OWN-AI-Java.git
cd Your-OWN-AI-Java
```



### Step 5 — Build and run

**Option A — plain `javac` (no Maven needed, recommended)**

| OS | Command |
| --- | --- |
| Windows (PowerShell / cmd) | `.\run.bat` |
| macOS / Linux | `./run.sh` |

The script compiles the sources into an `out/` folder and starts the server. If `./run.sh` says "permission denied", run `chmod +x run.sh` once.

**Option B — Maven**

```
mvn clean package
java -jar target/your-own-ai.jar
```

**Option C — compile by hand**

```
# macOS / Linux
mkdir -p out
javac -d out $(find src/main/java -name '*.java')
java -cp "out:src/main/resources" com.yourownai.Main
```

On Windows PowerShell:

```
mkdir out -Force
javac -d out (Get-ChildItem -Recurse src\main\java -Filter *.java).FullName
java -cp "out;src\main\resources" com.yourownai.Main
```

### Step 6 — Open the app

You should see:

```
=== VectorDB Engine (Java) ===
http://localhost:8080
20 demo vectors | 16 dims | HNSW+KD-Tree+BruteForce
Ollama: ONLINE
  embed model: nomic-embed-text  gen model: llama3.2
```

Now open your browser at **<http://localhost:8080>**.

If it says `Ollama: OFFLINE`, the demo-vector search still works — only the **Documents** and **Ask AI** tabs need Ollama.

---

## Using the application

### Tab 1 — Search (demo vectors)

- Type any concept in the search box: `binary tree`, `sushi`, `basketball`, `calculus`
- Choose the algorithm: **HNSW**, **KD-Tree** or **Brute Force**
- Choose the distance metric: **Cosine**, **Euclidean** or **Manhattan**
- Click **⚡ SEARCH** — results appear with their distances and the matching points glow on the scatter plot
- Click **▶ COMPARE ALL ALGOS** to run all three algorithms and compare their speed

The scatter plot shows all vectors projected to 2-D with PCA. The four semantic categories (CS, Math, Food, Sports)
form distinct clusters — this is what "semantic similarity" looks like.

### Tab 2 — Documents (real embeddings)

1. Type a title (e.g. `Operating Systems Notes`)
2. Paste any text — lecture notes, textbook paragraphs, a Wikipedia article
3. Click **⚡ EMBED & INSERT**
4. Long documents are split automatically into overlapping 250-word chunks (30-word overlap)
5. Each chunk gets its own real embedding and is stored in a separate HNSW index

### Tab 3 — Ask AI (RAG)

1. Insert some documents in Tab 2 first
2. Type a question about them
3. Click **🤖 ASK AI**

Behind the scenes:

```
1. Your question  → embedded with nomic-embed-text (768-D vector)
2. HNSW search    → finds the k most semantically similar chunks (cosine distance ≤ 0.7)
3. Retrieved text → sent as context to llama3.2
4. llama3.2       → generates the answer
```

Click the **context chips** under an answer to see exactly which chunks the AI used.

---

## Configuration

All settings are optional environment variables:

| Variable | Default | Meaning |
| --- | --- | --- |
| `PORT` | `8080` | HTTP port of the web UI and API |
| `HOST` | `127.0.0.1` | Address to bind to. Use `0.0.0.0` to reach the app from other devices on your network |
| `OLLAMA_URL` | `http://127.0.0.1:11434` | Where Ollama is running |
| `EMBED_MODEL` | `nomic-embed-text` | Model used to create embeddings |
| `GEN_MODEL` | `llama3.2` | Model used to write answers |

Examples:

```
# macOS / Linux
GEN_MODEL=llama3.2:1b PORT=9000 ./run.sh

# Windows PowerShell
$env:GEN_MODEL="llama3.2:1b"; $env:PORT="9000"; .\run.bat
```

### Use a smaller / faster LLM

If `llama3.2` is slow on your laptop, switch to the 1B model — no code change needed:

```
ollama pull llama3.2:1b
```

then start the app with `GEN_MODEL=llama3.2:1b` as shown above.

---

## REST API reference

The server exposes a REST API at `http://localhost:8080`.

### Demo-vector endpoints

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/search?v=f1,f2,...&k=5&metric=cosine&algo=hnsw` | k-NN search (`v` must have 16 values; `algo` = `hnsw` \| `kdtree` \| `bruteforce`; `metric` = `cosine` \| `euclidean` \| `manhattan`) |
| `POST` | `/insert` | Insert a demo vector — body `{"metadata":"...","category":"cs","embedding":[...16 floats...]}` |
| `DELETE` | `/delete/:id` | Delete a demo vector by id |
| `GET` | `/items` | List all demo vectors |
| `GET` | `/benchmark?v=...&k=5&metric=cosine` | Time all 3 algorithms on the same query |
| `GET` | `/hnsw-info` | HNSW graph structure and per-layer statistics |
| `GET` | `/stats` | Database statistics |

### Document and RAG endpoints

| Method | Endpoint | Body | Description |
| --- | --- | --- | --- |
| `POST` | `/doc/insert` | `{"title":"...","text":"..."}` | Chunk, embed and store a document |
| `GET` | `/doc/list` | — | List all stored chunks |
| `DELETE` | `/doc/delete/:id` | — | Delete one chunk |
| `POST` | `/doc/search` | `{"question":"...","k":3}` | Retrieval only (no LLM) |
| `POST` | `/doc/ask` | `{"question":"...","k":3}` | Full RAG: retrieve + generate |
| `GET` | `/status` | — | Ollama status and model info |

### Examples

Search (macOS / Linux / Git Bash):

```
curl "http://localhost:8080/search?v=0.9,0.8,0.7,0.6,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1&k=3&metric=cosine&algo=hnsw"
```

Ask a question (macOS / Linux / Git Bash):

```
curl -X POST http://localhost:8080/doc/ask -H "Content-Type: application/json" -d '{"question":"What is dynamic programming?","k":3}'
```

Ask a question (Windows PowerShell):

```
Invoke-RestMethod -Method Post -Uri http://localhost:8080/doc/ask -ContentType "application/json" -Body '{"question":"What is dynamic programming?","k":3}'
```

---

## Project structure

```
Your-OWN-AI-Java/
├── pom.xml                              ← Maven build (optional)
├── run.sh / run.bat                     ← one-command build + run (plain javac)
├── LICENSE
├── README.md                            ← this file
└── src/main/
    ├── java/com/yourownai/
    │   ├── Main.java                    ← entry point: config, start-up, HTTP server
    │   ├── DemoData.java                ← the 20 pre-loaded 16-D demo vectors
    │   ├── model/
    │   │   ├── VectorItem.java          ← id + metadata + category + embedding
    │   │   └── Neighbor.java            ← (distance, id) search result
    │   ├── distance/
    │   │   ├── DistanceFn.java          ← functional interface
    │   │   └── Distance.java            ← cosine, Euclidean, Manhattan
    │   ├── index/
    │   │   ├── BruteForce.java          ← exact linear scan,            O(N·d)
    │   │   ├── KDTree.java              ← exact axis-aligned tree,      O(log N) in low dimensions
    │   │   └── HNSW.java                ← approximate multilayer graph, O(log N)
    │   ├── db/
    │   │   ├── VectorDB.java            ← 16-D demo database over all 3 indexes
    │   │   ├── DocumentDB.java          ← HNSW over real Ollama embeddings (768-D)
    │   │   └── DocItem.java             ← one stored document chunk
    │   ├── ollama/
    │   │   └── OllamaClient.java        ← HTTP client for /api/embeddings and /api/generate
    │   ├── server/
    │   │   └── ApiHandler.java          ← REST routes + serves the front-end
    │   └── util/
    │       ├── Json.java                ← tiny JSON helpers (no library needed)
    │       └── TextChunker.java         ← overlapping word-based chunking
    └── resources/static/
        └── index.html                   ← front-end (PCA scatter plot, chat UI, benchmark)
```

### Java ↔ original C++ mapping

| C++ (`main.cpp`) | Java |
| --- | --- |
| `httplib.h` HTTP server | `com.sun.net.httpserver.HttpServer` (built into the JDK) |
| `httplib::Client` → Ollama | `java.net.http.HttpClient` (built into the JDK) |
| `struct VectorItem` | `record VectorItem` |
| `std::priority_queue` | `java.util.PriorityQueue` |
| `std::mutex` + `lock_guard` | `synchronized` methods |
| hand-written JSON string building | `util/Json.java` |

---

## Algorithm deep dive

### HNSW (Hierarchical Navigable Small World)

Every node is assigned a random maximum layer. Layer 0 contains all nodes with many connections; higher layers have
exponentially fewer nodes with longer-range links.

- **Insert:** start at the top layer and greedily find the nearest node, drop one layer, repeat. From the node's own
  top layer down to layer 0, run a beam search (`efConstruction = 200`) and connect it bidirectionally to its `M = 16`
  nearest neighbours (`2·M` on layer 0).
- **Search:** the same greedy descent, then on layer 0 expand to the `ef = 50` best candidates with a priority queue.
- **Why it is fast:** the upper layers act like a highway — you reach the right neighbourhood quickly, then zoom in on layer 0.

### KD-Tree (K-Dimensional Tree)

Binary space partitioning: each node splits space along one dimension, cycling through all dimensions. A search skips an
entire subtree when the splitting plane is farther away than the current k-th best result.

**Weakness:** it degrades with high dimensions (the curse of dimensionality). It works well up to about 20-D and is close to
brute force at 768-D. The pruning bound is exact for Euclidean and Manhattan distance and only approximate for cosine distance.

### Why HNSW wins in high dimensions

KD-Tree pruning relies on axis-aligned distance bounds. In high dimensions almost all of the space lies near the boundary of
the hypersphere, so hardly any subtree can be pruned. HNSW's graph-based approach does not have this problem.

---

## Java-specific notes

- **JIT warm-up.** The JVM compiles hot code on the fly, so the very first queries of a fresh JVM are slow. The server runs a
  few thousand throw-away searches at start-up so the latency and benchmark numbers shown in the UI are realistic.
  With only 20 demo vectors, differences between the three algorithms are tiny (microseconds) — the benefit of HNSW appears with
  thousands of vectors.
- **Any port works.** The server rewrites the front-end's API address when it serves `index.html`, so `PORT=9000` just works.
- **Safe by default.** The server binds to `127.0.0.1` (your own machine only). Set `HOST=0.0.0.0` only on networks you trust —
  the API has no authentication.
- **Everything is in memory.** Documents and vectors disappear when the server stops.
- **Embedding endpoint fallback.** `OllamaClient` tries Ollama's classic `/api/embeddings` endpoint first and falls back to the newer
  `/api/embed` one, so it works across Ollama versions.

---

## Troubleshooting

| Problem | Fix |
| --- | --- |
| `javac: command not found` / `'javac' is not recognized` | You have only a JRE. Install a **JDK** 17+ (Step 1) and open a new terminal |
| `error: release version 17 not supported` | Your JDK is older than 17 — install a newer one |
| `Ollama: OFFLINE` in the header | Start Ollama (`ollama serve`) and make sure both models are pulled (`ollama list`) |
| Embedding takes very long the first time | Ollama is loading the model into memory — wait a minute and retry |
| `Address already in use` / port 8080 busy | Start with another port (`PORT=9000`), or free the port: Windows `netstat -ano \| findstr 8080` then `taskkill /PID <pid> /F`; macOS/Linux `lsof -i :8080` then `kill <pid>` |
| LLM answers are slow | Normal on a laptop CPU (10–30 s). Use `GEN_MODEL=llama3.2:1b` |
| `./run.sh: Permission denied` | Run `chmod +x run.sh` once |
| Page shows "Connecting to VectorDB…" | The Java server is not running (check the terminal for errors) or it uses a different `PORT` — open the exact URL printed at start-up |

---

## License

MIT. See [LICENSE](LICENSE).
