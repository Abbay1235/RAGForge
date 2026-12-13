package com.yourownai.server;

import com.sun.net.httpserver.HttpExchange;
import com.sun.net.httpserver.HttpHandler;
import com.yourownai.db.DocItem;
import com.yourownai.db.DocumentDB;
import com.yourownai.db.VectorDB;
import com.yourownai.distance.Distance;
import com.yourownai.index.HNSW;
import com.yourownai.model.VectorItem;
import com.yourownai.ollama.OllamaClient;
import com.yourownai.util.Json;
import com.yourownai.util.TextChunker;

import java.io.IOException;
import java.io.InputStream;
import java.net.URLDecoder;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Routes every HTTP request to the right endpoint. The JSON shapes are identical to the
 * original C++ server, so the unchanged index.html front-end works against it.
 */
public class ApiHandler implements HttpHandler {

    private static final Pattern DELETE_VECTOR = Pattern.compile("^/delete/(\\d+)$");
    private static final Pattern DELETE_DOC = Pattern.compile("^/doc/delete/(\\d+)$");

    private final VectorDB db;
    private final DocumentDB docDB;
    private final OllamaClient ollama;
    private final int dims;

    public ApiHandler(VectorDB db, DocumentDB docDB, OllamaClient ollama) {
        this.db = db;
        this.docDB = docDB;
        this.ollama = ollama;
        this.dims = db.dims;
    }

    @Override
    public void handle(HttpExchange ex) throws IOException {
        try {
            route(ex);
        } catch (Exception e) {
            e.printStackTrace();
            json(ex, 500, "{\"error\":" + Json.quote(String.valueOf(e.getMessage())) + "}");
        } finally {
            ex.close();
        }
    }

    private void route(HttpExchange ex) throws IOException {
        String method = ex.getRequestMethod();
        String path = ex.getRequestURI().getPath();
        Map<String, String> query = parseQuery(ex.getRequestURI().getRawQuery());

        if ("OPTIONS".equals(method)) { // CORS pre-flight
            cors(ex);
            ex.sendResponseHeaders(204, -1);
            return;
        }

        switch (method) {
            case "GET" -> {
                switch (path) {
                    case "/", "/index.html" -> serveIndex(ex);
                    case "/search" -> search(ex, query);
                    case "/items" -> items(ex);
                    case "/benchmark" -> benchmark(ex, query);
                    case "/hnsw-info" -> hnswInfo(ex);
                    case "/doc/list" -> docList(ex);
                    case "/status" -> status(ex);
                    case "/stats" -> stats(ex);
                    default -> notFound(ex);
                }
            }
            case "POST" -> {
                String body = new String(ex.getRequestBody().readAllBytes(), StandardCharsets.UTF_8);
                switch (path) {
                    case "/insert" -> insert(ex, body);
                    case "/doc/insert" -> docInsert(ex, body);
                    case "/doc/search" -> docSearch(ex, body);
                    case "/doc/ask" -> docAsk(ex, body);
                    default -> notFound(ex);
                }
            }
            case "DELETE" -> {
                Matcher m1 = DELETE_VECTOR.matcher(path);
                Matcher m2 = DELETE_DOC.matcher(path);
                if (m1.matches()) {
                    json(ex, 200, "{\"ok\":" + db.remove(Integer.parseInt(m1.group(1))) + "}");
                } else if (m2.matches()) {
                    json(ex, 200, "{\"ok\":" + docDB.remove(Integer.parseInt(m2.group(1))) + "}");
                } else {
                    notFound(ex);
                }
            }
            default -> notFound(ex);
        }
    }

    // ───────────────────────── DEMO VECTOR ENDPOINTS ─────────────────────────

    /** GET /search?v=f1,f2,...&k=5&metric=cosine&algo=hnsw */
    private void search(HttpExchange ex, Map<String, String> q) throws IOException {
        float[] v = Json.parseFloats(q.get("v"));
        if (v.length != dims) { json(ex, 400, "{\"error\":\"need " + dims + "D vector\"}"); return; }
        int k = intParam(q, "k", 5);
        String metric = q.getOrDefault("metric", "cosine");
        String algo = q.getOrDefault("algo", "hnsw");
        if (metric.isEmpty()) metric = "cosine";
        if (algo.isEmpty()) algo = "hnsw";

        VectorDB.SearchOut out = db.search(v, k, metric, algo);
        StringBuilder sb = new StringBuilder("{\"results\":[");
        for (int i = 0; i < out.hits().size(); i++) {
            if (i > 0) sb.append(',');
            VectorDB.Hit h = out.hits().get(i);
            sb.append("{\"id\":").append(h.id())
              .append(",\"metadata\":").append(Json.quote(h.meta()))
              .append(",\"category\":").append(Json.quote(h.cat()))
              .append(",\"distance\":").append(Json.num(h.dist(), 6))
              .append(",\"embedding\":").append(Json.vec(h.emb())).append('}');
        }
        sb.append("],\"latencyUs\":").append(out.micros())
          .append(",\"algo\":").append(Json.quote(out.algo()))
          .append(",\"metric\":").append(Json.quote(out.metric())).append('}');
        json(ex, 200, sb.toString());
    }

    /** POST /insert {"metadata":"...","category":"cs","embedding":[...16 floats...]} */
    private void insert(HttpExchange ex, String body) throws IOException {
        String meta = Json.extractStr(body, "metadata");
        String cat = Json.extractStr(body, "category");
        float[] emb = Json.extractFloatArray(body, "embedding");
        if (meta.isEmpty() || emb.length != dims) {
            json(ex, 400, "{\"error\":\"invalid body\"}");
            return;
        }
        int id = db.insert(meta, cat, emb, Distance.COSINE);
        json(ex, 200, "{\"id\":" + id + "}");
    }

    private void items(HttpExchange ex) throws IOException {
        StringBuilder sb = new StringBuilder("[");
        boolean first = true;
        for (VectorItem v : db.all()) {
            if (!first) sb.append(',');
            first = false;
            sb.append("{\"id\":").append(v.id())
              .append(",\"metadata\":").append(Json.quote(v.metadata()))
              .append(",\"category\":").append(Json.quote(v.category()))
              .append(",\"embedding\":").append(Json.vec(v.emb())).append('}');
        }
        json(ex, 200, sb.append(']').toString());
    }

    /** GET /benchmark?v=...&k=5&metric=cosine */
    private void benchmark(HttpExchange ex, Map<String, String> q) throws IOException {
        float[] v = Json.parseFloats(q.get("v"));
        if (v.length != dims) { json(ex, 400, "{\"error\":\"need " + dims + "D vector\"}"); return; }
        String metric = q.getOrDefault("metric", "cosine");
        if (metric.isEmpty()) metric = "cosine";
        VectorDB.BenchOut b = db.benchmark(v, intParam(q, "k", 5), metric);
        json(ex, 200, "{\"bruteforceUs\":" + b.bruteForceUs() + ",\"kdtreeUs\":" + b.kdTreeUs()
                + ",\"hnswUs\":" + b.hnswUs() + ",\"itemCount\":" + b.itemCount() + "}");
    }

    private void hnswInfo(HttpExchange ex) throws IOException {
        HNSW.GraphInfo gi = db.hnswInfo();
        StringBuilder sb = new StringBuilder();
        sb.append("{\"topLayer\":").append(gi.topLayer())
          .append(",\"nodeCount\":").append(gi.nodeCount())
          .append(",\"nodesPerLayer\":").append(intArray(gi.nodesPerLayer()))
          .append(",\"edgesPerLayer\":").append(intArray(gi.edgesPerLayer()))
          .append(",\"nodes\":[");
        for (int i = 0; i < gi.nodes().size(); i++) {
            if (i > 0) sb.append(',');
            HNSW.NodeView n = gi.nodes().get(i);
            sb.append("{\"id\":").append(n.id())
              .append(",\"metadata\":").append(Json.quote(n.metadata()))
              .append(",\"category\":").append(Json.quote(n.category()))
              .append(",\"maxLyr\":").append(n.maxLyr()).append('}');
        }
        sb.append("],\"edges\":[");
        for (int i = 0; i < gi.edges().size(); i++) {
            if (i > 0) sb.append(',');
            HNSW.EdgeView e = gi.edges().get(i);
            sb.append("{\"src\":").append(e.src()).append(",\"dst\":").append(e.dst())
              .append(",\"lyr\":").append(e.lyr()).append('}');
        }
        json(ex, 200, sb.append("]}").toString());
    }

    // ───────────────────────── DOCUMENT + RAG ENDPOINTS ─────────────────────────

    /** POST /doc/insert {"title":"...","text":"..."} - chunk, embed via Ollama, store. */
    private void docInsert(HttpExchange ex, String body) throws IOException {
        String title = Json.extractStr(body, "title");
        String text = Json.extractStr(body, "text");
        if (title.isEmpty() || text.isEmpty()) {
            json(ex, 400, "{\"error\":\"need title and text\"}");
            return;
        }
        List<String> chunks = TextChunker.chunk(text, 250, 30);
        // Embed everything first, so a failure half-way leaves nothing partially inserted.
        List<float[]> embeddings = new ArrayList<>();
        for (String c : chunks) {
            float[] emb = ollama.embed(c);
            if (emb.length == 0) {
                json(ex, 503, "{\"error\":\"Ollama unavailable. Install from https://ollama.com then run: "
                        + "ollama pull " + ollama.embedModel + " && ollama pull " + ollama.genModel + "\"}");
                return;
            }
            embeddings.add(emb);
        }
        List<Integer> ids = new ArrayList<>();
        for (int i = 0; i < chunks.size(); i++) {
            String chunkTitle = chunks.size() > 1
                    ? title + " [" + (i + 1) + "/" + chunks.size() + "]"
                    : title;
            ids.add(docDB.insert(chunkTitle, chunks.get(i), embeddings.get(i)));
        }
        StringBuilder sb = new StringBuilder("{\"ids\":[");
        for (int i = 0; i < ids.size(); i++) {
            if (i > 0) sb.append(',');
            sb.append(ids.get(i));
        }
        sb.append("],\"chunks\":").append(chunks.size()).append(",\"dims\":").append(docDB.getDims()).append('}');
        json(ex, 200, sb.toString());
    }

    private void docList(HttpExchange ex) throws IOException {
        StringBuilder sb = new StringBuilder("[");
        boolean first = true;
        for (DocItem d : docDB.all()) {
            if (!first) sb.append(',');
            first = false;
            String text = d.text();
            int cut = Math.min(120, text.length());
            if (cut < text.length() && cut > 0 && Character.isHighSurrogate(text.charAt(cut - 1))) cut--;
            String preview = text.substring(0, cut) + (text.length() > 120 ? "…" : "");
            int words = text.isBlank() ? 0 : text.trim().split("\\s+").length;
            sb.append("{\"id\":").append(d.id())
              .append(",\"title\":").append(Json.quote(d.title()))
              .append(",\"preview\":").append(Json.quote(preview))
              .append(",\"words\":").append(words).append('}');
        }
        json(ex, 200, sb.append(']').toString());
    }

    /** POST /doc/search {"question":"...","k":3} - retrieval only (used by the scatter-plot UI). */
    private void docSearch(HttpExchange ex, String body) throws IOException {
        String question = Json.extractStr(body, "question");
        int k = clampK(Json.extractInt(body, "k", 3));
        if (question.isEmpty()) { json(ex, 400, "{\"error\":\"need question\"}"); return; }
        float[] qEmb = ollama.embed(question);
        if (qEmb.length == 0) { json(ex, 503, "{\"error\":\"Ollama unavailable\"}"); return; }

        List<DocumentDB.DocHit> hits = docDB.search(qEmb, k);
        StringBuilder sb = new StringBuilder("{\"contexts\":[");
        for (int i = 0; i < hits.size(); i++) {
            if (i > 0) sb.append(',');
            DocumentDB.DocHit h = hits.get(i);
            sb.append("{\"id\":").append(h.item().id())
              .append(",\"title\":").append(Json.quote(h.item().title()))
              .append(",\"distance\":").append(Json.num(h.dist(), 4)).append('}');
        }
        json(ex, 200, sb.append("]}").toString());
    }

    /** POST /doc/ask {"question":"...","k":3} - full RAG: embed -> retrieve -> generate. */
    private void docAsk(HttpExchange ex, String body) throws IOException {
        String question = Json.extractStr(body, "question");
        int k = clampK(Json.extractInt(body, "k", 3));
        if (question.isEmpty()) { json(ex, 400, "{\"error\":\"need question\"}"); return; }

        // 1) embed the question
        float[] qEmb = ollama.embed(question);
        if (qEmb.length == 0) { json(ex, 503, "{\"error\":\"Ollama unavailable\"}"); return; }

        // 2) retrieve the top-k most similar chunks
        List<DocumentDB.DocHit> hits = docDB.search(qEmb, k);

        // 3) build the prompt
        StringBuilder ctx = new StringBuilder();
        for (int i = 0; i < hits.size(); i++) {
            ctx.append('[').append(i + 1).append("] ").append(hits.get(i).item().title()).append(":\n")
               .append(hits.get(i).item().text()).append("\n\n");
        }
        String prompt = "You are a helpful assistant. Answer the user's question directly. "
                + "Use the provided context if it contains relevant information. "
                + "If it doesn't, just use your own general knowledge. "
                + "IMPORTANT: Do NOT mention the 'context', 'provided text', or say things like "
                + "'the context doesn't mention'. Just answer the question naturally.\n\n"
                + "Context:\n" + ctx + "Question: " + question + "\n\nAnswer:";

        // 4) generate the answer
        String answer = ollama.generate(prompt);

        // 5) return answer + the chunks that were used
        StringBuilder sb = new StringBuilder();
        sb.append("{\"answer\":").append(Json.quote(answer))
          .append(",\"model\":").append(Json.quote(ollama.genModel))
          .append(",\"contexts\":[");
        for (int i = 0; i < hits.size(); i++) {
            if (i > 0) sb.append(',');
            DocumentDB.DocHit h = hits.get(i);
            sb.append("{\"id\":").append(h.item().id())
              .append(",\"title\":").append(Json.quote(h.item().title()))
              .append(",\"text\":").append(Json.quote(h.item().text()))
              .append(",\"distance\":").append(Json.num(h.dist(), 4)).append('}');
        }
        sb.append("],\"docCount\":").append(docDB.size()).append('}');
        json(ex, 200, sb.toString());
    }

    private void status(HttpExchange ex) throws IOException {
        boolean up = ollama.isAvailable();
        json(ex, 200, "{\"ollamaAvailable\":" + up
                + ",\"embedModel\":" + Json.quote(ollama.embedModel)
                + ",\"genModel\":" + Json.quote(ollama.genModel)
                + ",\"docCount\":" + docDB.size()
                + ",\"docDims\":" + docDB.getDims()
                + ",\"demoDims\":" + dims
                + ",\"demoCount\":" + db.size() + "}");
    }

    private void stats(HttpExchange ex) throws IOException {
        json(ex, 200, "{\"count\":" + db.size() + ",\"dims\":" + dims
                + ",\"algorithms\":[\"bruteforce\",\"kdtree\",\"hnsw\"]"
                + ",\"metrics\":[\"euclidean\",\"cosine\",\"manhattan\"]}");
    }

    // ───────────────────────── STATIC FRONT-END ─────────────────────────

    /** Serves static/index.html from the classpath. */
    private void serveIndex(HttpExchange ex) throws IOException {
        try (InputStream in = ApiHandler.class.getResourceAsStream("/static/index.html")) {
            if (in == null) { notFound(ex); return; }
            String html = new String(in.readAllBytes(), StandardCharsets.UTF_8);
            // The page calls the API on http://localhost:8080. Make it relative so any PORT works.
            html = html.replaceFirst("const\\s+API\\s*=\\s*'[^']*'\\s*;", "const API = '';");
            send(ex, 200, "text/html; charset=utf-8", html.getBytes(StandardCharsets.UTF_8));
        }
    }

    // ───────────────────────── HELPERS ─────────────────────────

    private static int clampK(int k) {
        return Math.max(1, Math.min(k, 100));
    }

    private static int intParam(Map<String, String> q, String key, int def) {
        try {
            return clampK(Integer.parseInt(q.get(key)));
        } catch (Exception e) {
            return def;
        }
    }

    private static String intArray(int[] a) {
        StringBuilder sb = new StringBuilder("[");
        for (int i = 0; i < a.length; i++) {
            if (i > 0) sb.append(',');
            sb.append(a[i]);
        }
        return sb.append(']').toString();
    }

    private static Map<String, String> parseQuery(String raw) {
        Map<String, String> m = new HashMap<>();
        if (raw == null || raw.isEmpty()) return m;
        for (String pair : raw.split("&")) {
            int eq = pair.indexOf('=');
            String k = eq < 0 ? pair : pair.substring(0, eq);
            String v = eq < 0 ? "" : pair.substring(eq + 1);
            m.put(URLDecoder.decode(k, StandardCharsets.UTF_8), URLDecoder.decode(v, StandardCharsets.UTF_8));
        }
        return m;
    }

    private static void cors(HttpExchange ex) {
        ex.getResponseHeaders().set("Access-Control-Allow-Origin", "*");
        ex.getResponseHeaders().set("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS");
        ex.getResponseHeaders().set("Access-Control-Allow-Headers", "Content-Type");
    }

    private static void json(HttpExchange ex, int status, String body) throws IOException {
        send(ex, status, "application/json; charset=utf-8", body.getBytes(StandardCharsets.UTF_8));
    }

    private static void notFound(HttpExchange ex) throws IOException {
        json(ex, 404, "{\"error\":\"not found\"}");
    }

    private static void send(HttpExchange ex, int status, String contentType, byte[] bytes) throws IOException {
        cors(ex);
        ex.getResponseHeaders().set("Content-Type", contentType);
        ex.sendResponseHeaders(status, bytes.length);
        ex.getResponseBody().write(bytes);
    }
}
