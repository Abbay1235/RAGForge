package com.yourownai;

import com.sun.net.httpserver.HttpServer;
import com.yourownai.db.DocumentDB;
import com.yourownai.db.VectorDB;
import com.yourownai.ollama.OllamaClient;
import com.yourownai.server.ApiHandler;

import java.net.InetSocketAddress;
import java.util.Random;
import java.util.concurrent.Executors;

/**
 * Your-OWN-AI (Java edition) - a vector database built from scratch with
 * HNSW, KD-Tree and Brute Force search, plus a RAG pipeline powered by a local Ollama LLM.
 *
 * Configuration (all optional, via environment variables):
 *   HOST         address to bind to          (default 127.0.0.1; use 0.0.0.0 to expose on your network)
 *   PORT         HTTP port                   (default 8080)
 *   OLLAMA_URL   Ollama server               (default http://127.0.0.1:11434)
 *   EMBED_MODEL  embedding model             (default nomic-embed-text)
 *   GEN_MODEL    text-generation model       (default llama3.2)
 */
public final class Main {
    static final int DIMS = 16; // dimension of the demo vectors

    public static void main(String[] args) throws Exception {
        String host = env("HOST", "127.0.0.1");
        int port = Integer.parseInt(env("PORT", "8080"));
        OllamaClient ollama = new OllamaClient(
                env("OLLAMA_URL", "http://127.0.0.1:11434"),
                env("EMBED_MODEL", "nomic-embed-text"),
                env("GEN_MODEL", "llama3.2"));

        VectorDB db = new VectorDB(DIMS);
        DocumentDB docDB = new DocumentDB();
        DemoData.load(db);
        warmUp(db);

        HttpServer server = HttpServer.create(new InetSocketAddress(host, port), 0);
        server.createContext("/", new ApiHandler(db, docDB, ollama));
        server.setExecutor(Executors.newFixedThreadPool(16));
        server.start();

        boolean ollamaUp = ollama.isAvailable();
        System.out.println("=== VectorDB Engine (Java) ===");
        System.out.println("http://localhost:" + port);
        System.out.println(db.size() + " demo vectors | " + DIMS + " dims | HNSW+KD-Tree+BruteForce");
        System.out.println("Ollama: " + (ollamaUp ? "ONLINE" : "OFFLINE (install from ollama.com)"));
        if (ollamaUp) {
            System.out.println("  embed model: " + ollama.embedModel + "  gen model: " + ollama.genModel);
        }
    }

    /**
     * The JVM compiles hot code on the fly (JIT). Running a few thousand throw-away searches at
     * start-up makes the first real query - and the benchmark button - show realistic timings.
     */
    private static void warmUp(VectorDB db) {
        Random r = new Random(1);
        String[] algos = {"bruteforce", "kdtree", "hnsw"};
        String[] metrics = {"cosine", "euclidean", "manhattan"};
        for (int i = 0; i < 3000; i++) {
            float[] q = new float[DIMS];
            for (int j = 0; j < DIMS; j++) q[j] = r.nextFloat();
            db.search(q, 5, metrics[i % 3], algos[i % 3]);
        }
    }

    private static String env(String key, String def) {
        String v = System.getenv(key);
        return (v == null || v.isBlank()) ? def : v.trim();
    }
}
