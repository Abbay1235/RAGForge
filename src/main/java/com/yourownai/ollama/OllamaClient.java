package com.yourownai.ollama;

import com.yourownai.util.Json;

import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.time.Duration;

/**
 * Minimal client for a local Ollama server (https://ollama.com), built on the JDK's
 * java.net.http.HttpClient - no external libraries needed.
 *
 *   embed()    -> POST /api/embeddings  (falls back to the newer /api/embed)
 *   generate() -> POST /api/generate    (non-streaming)
 */
public class OllamaClient {
    private final String baseUrl;
    private final HttpClient http = HttpClient.newBuilder()
            .connectTimeout(Duration.ofSeconds(3))
            .build();

    public final String embedModel;
    public final String genModel;

    public OllamaClient(String baseUrl, String embedModel, String genModel) {
        this.baseUrl = baseUrl.endsWith("/") ? baseUrl.substring(0, baseUrl.length() - 1) : baseUrl;
        this.embedModel = embedModel;
        this.genModel = genModel;
    }

    public boolean isAvailable() {
        try {
            HttpRequest req = HttpRequest.newBuilder(URI.create(baseUrl + "/api/tags"))
                    .timeout(Duration.ofSeconds(2)).GET().build();
            return http.send(req, HttpResponse.BodyHandlers.ofString()).statusCode() == 200;
        } catch (Exception e) {
            return false;
        }
    }

    /** Returns an empty array if Ollama is not running or the model is missing. */
    public float[] embed(String text) {
        // Classic endpoint (what the original C++ project used)
        String body = "{\"model\":" + Json.quote(embedModel) + ",\"prompt\":" + Json.quote(text) + "}";
        String res = post("/api/embeddings", body, Duration.ofSeconds(60));
        if (res != null) {
            float[] v = Json.extractFloatArray(res, "embedding");
            if (v.length > 0) return v;
        }
        // Newer endpoint, in case /api/embeddings is unavailable in your Ollama version
        body = "{\"model\":" + Json.quote(embedModel) + ",\"input\":" + Json.quote(text) + "}";
        res = post("/api/embed", body, Duration.ofSeconds(60));
        if (res != null) return Json.extractFloatArray(res, "embeddings");
        return new float[0];
    }

    /** Returns the model's answer, or an "ERROR: ..." string if Ollama is unavailable. */
    public String generate(String prompt) {
        String body = "{\"model\":" + Json.quote(genModel) + ",\"prompt\":" + Json.quote(prompt)
                + ",\"stream\":false}";
        String res = post("/api/generate", body, Duration.ofSeconds(180)); // LLMs can be slow
        if (res == null) return "ERROR: Ollama unavailable. Run: ollama serve";
        return Json.extractStr(res, "response");
    }

    /** POSTs JSON; returns the response body for HTTP 200, otherwise null. */
    private String post(String path, String jsonBody, Duration timeout) {
        try {
            HttpRequest req = HttpRequest.newBuilder(URI.create(baseUrl + path))
                    .timeout(timeout)
                    .header("Content-Type", "application/json")
                    .POST(HttpRequest.BodyPublishers.ofString(jsonBody))
                    .build();
            HttpResponse<String> r = http.send(req, HttpResponse.BodyHandlers.ofString());
            return r.statusCode() == 200 ? r.body() : null;
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            return null;
        } catch (Exception e) {
            return null;
        }
    }
}
