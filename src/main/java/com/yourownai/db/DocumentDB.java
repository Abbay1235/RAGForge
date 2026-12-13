package com.yourownai.db;

import com.yourownai.distance.Distance;
import com.yourownai.index.BruteForce;
import com.yourownai.index.HNSW;
import com.yourownai.model.Neighbor;
import com.yourownai.model.VectorItem;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/** Document store for the RAG pipeline: HNSW index over real Ollama embeddings (cosine distance). */
public class DocumentDB {

    public record DocHit(float dist, DocItem item) { }

    private final Map<Integer, DocItem> store = new LinkedHashMap<>();
    private final HNSW hnsw = new HNSW(16, 200);
    private final BruteForce bf = new BruteForce(); // exact search is used while the set is small
    private int nextId = 1;
    private int dims = 0; // set by the first inserted embedding

    public synchronized int insert(String title, String text, float[] emb) {
        if (dims == 0) dims = emb.length;
        DocItem item = new DocItem(nextId++, title, text, emb);
        store.put(item.id(), item);
        VectorItem vi = new VectorItem(item.id(), title, "doc", emb);
        hnsw.insert(vi, Distance.COSINE);
        bf.insert(vi);
        return item.id();
    }

    /** Top-k most similar chunks whose cosine distance is at most maxDist. */
    public synchronized List<DocHit> search(float[] q, int k, float maxDist) {
        if (store.isEmpty()) return new ArrayList<>();
        List<Neighbor> raw = store.size() < 10
                ? bf.knn(q, k, Distance.COSINE)
                : hnsw.knn(q, k, 50, Distance.COSINE);
        List<DocHit> out = new ArrayList<>();
        for (Neighbor n : raw) {
            DocItem d = store.get(n.id());
            if (d != null && n.dist() <= maxDist) out.add(new DocHit(n.dist(), d));
        }
        return out;
    }

    public List<DocHit> search(float[] q, int k) {
        return search(q, k, 0.7f);
    }

    public synchronized boolean remove(int id) {
        if (store.remove(id) == null) return false;
        hnsw.remove(id);
        bf.remove(id);
        return true;
    }

    public synchronized List<DocItem> all() {
        return new ArrayList<>(store.values());
    }

    public synchronized int size() {
        return store.size();
    }

    public synchronized int getDims() {
        return dims;
    }
}
