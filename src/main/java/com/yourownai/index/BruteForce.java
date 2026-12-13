package com.yourownai.index;

import com.yourownai.distance.DistanceFn;
import com.yourownai.model.Neighbor;
import com.yourownai.model.VectorItem;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;

/** Exact linear scan: O(N*d). The baseline the other algorithms are compared against. */
public class BruteForce {
    private final List<VectorItem> items = new ArrayList<>();

    public void insert(VectorItem v) {
        items.add(v);
    }

    public void remove(int id) {
        items.removeIf(v -> v.id() == id);
    }

    public List<Neighbor> knn(float[] q, int k, DistanceFn dist) {
        List<Neighbor> r = new ArrayList<>(items.size());
        for (VectorItem v : items) r.add(new Neighbor(dist.apply(q, v.emb()), v.id()));
        Collections.sort(r);
        return r.size() > k ? new ArrayList<>(r.subList(0, k)) : r;
    }
}
