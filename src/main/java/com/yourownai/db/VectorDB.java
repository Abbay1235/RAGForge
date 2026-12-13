package com.yourownai.db;

import com.yourownai.distance.Distance;
import com.yourownai.distance.DistanceFn;
import com.yourownai.index.BruteForce;
import com.yourownai.index.HNSW;
import com.yourownai.index.KDTree;
import com.yourownai.model.Neighbor;
import com.yourownai.model.VectorItem;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Demo vector database (16-D). Every vector is stored in all three indexes
 * (Brute Force, KD-Tree, HNSW) so the algorithms can be compared side by side.
 */
public class VectorDB {

    public record Hit(int id, String meta, String cat, float[] emb, float dist) { }
    public record SearchOut(List<Hit> hits, long micros, String algo, String metric) { }
    public record BenchOut(long bruteForceUs, long kdTreeUs, long hnswUs, int itemCount) { }

    private final Map<Integer, VectorItem> store = new LinkedHashMap<>();
    private final BruteForce bf = new BruteForce();
    private final KDTree kdt;
    private final HNSW hnsw = new HNSW(16, 200);
    private int nextId = 1;
    public final int dims;

    public VectorDB(int dims) {
        this.dims = dims;
        this.kdt = new KDTree(dims);
    }

    public synchronized int insert(String meta, String cat, float[] emb, DistanceFn dist) {
        VectorItem v = new VectorItem(nextId++, meta, cat, emb);
        store.put(v.id(), v);
        bf.insert(v);
        kdt.insert(v);
        hnsw.insert(v, dist);
        return v.id();
    }

    public synchronized boolean remove(int id) {
        if (store.remove(id) == null) return false;
        bf.remove(id);
        hnsw.remove(id);
        kdt.rebuild(store.values());
        return true;
    }

    public synchronized SearchOut search(float[] q, int k, String metric, String algo) {
        DistanceFn dfn = Distance.byName(metric);
        long t0 = System.nanoTime();
        List<Neighbor> raw;
        if ("bruteforce".equals(algo)) raw = bf.knn(q, k, dfn);
        else if ("kdtree".equals(algo)) raw = kdt.knn(q, k, dfn);
        else raw = hnsw.knn(q, k, 50, dfn);
        long us = (System.nanoTime() - t0) / 1000;

        List<Hit> hits = new ArrayList<>();
        for (Neighbor n : raw) {
            VectorItem v = store.get(n.id());
            if (v != null) hits.add(new Hit(v.id(), v.metadata(), v.category(), v.emb(), n.dist()));
        }
        return new SearchOut(hits, us, algo, metric);
    }

    public synchronized BenchOut benchmark(float[] q, int k, String metric) {
        DistanceFn dfn = Distance.byName(metric);
        long bfUs = time(() -> bf.knn(q, k, dfn));
        long kdUs = time(() -> kdt.knn(q, k, dfn));
        long hnswUs = time(() -> hnsw.knn(q, k, 50, dfn));
        return new BenchOut(bfUs, kdUs, hnswUs, store.size());
    }

    private static long time(Runnable r) {
        long t = System.nanoTime();
        r.run();
        return (System.nanoTime() - t) / 1000;
    }

    public synchronized List<VectorItem> all() {
        return new ArrayList<>(store.values());
    }

    public synchronized HNSW.GraphInfo hnswInfo() {
        return hnsw.getInfo();
    }

    public synchronized int size() {
        return store.size();
    }
}
