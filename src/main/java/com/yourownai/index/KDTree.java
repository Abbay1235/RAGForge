package com.yourownai.index;

import com.yourownai.distance.DistanceFn;
import com.yourownai.model.Neighbor;
import com.yourownai.model.VectorItem;

import java.util.ArrayList;
import java.util.Collection;
import java.util.Collections;
import java.util.Comparator;
import java.util.List;
import java.util.PriorityQueue;

/**
 * K-Dimensional tree: binary space partitioning that cycles through the axes.
 * Subtrees are pruned when the splitting plane is farther away than the current
 * k-th best distance. (The pruning bound is exact for Euclidean and Manhattan,
 * and only approximate for cosine distance.)
 */
public class KDTree {
    private static final class Node {
        final VectorItem item;
        Node left, right;
        Node(VectorItem item) { this.item = item; }
    }

    private Node root;
    private final int dims;

    public KDTree(int dims) {
        this.dims = dims;
    }

    public void insert(VectorItem v) {
        if (root == null) { root = new Node(v); return; }
        Node n = root;
        int depth = 0;
        while (true) {
            int ax = depth % dims;
            if (v.emb()[ax] < n.item.emb()[ax]) {
                if (n.left == null) { n.left = new Node(v); return; }
                n = n.left;
            } else {
                if (n.right == null) { n.right = new Node(v); return; }
                n = n.right;
            }
            depth++;
        }
    }

    public void rebuild(Collection<VectorItem> items) {
        root = null;
        for (VectorItem v : items) insert(v);
    }

    public List<Neighbor> knn(float[] q, int k, DistanceFn dist) {
        // max-heap: the worst of the current best-k sits on top
        PriorityQueue<Neighbor> heap = new PriorityQueue<>(Comparator.reverseOrder());
        search(root, q, k, 0, dist, heap);
        List<Neighbor> r = new ArrayList<>(heap);
        Collections.sort(r);
        return r;
    }

    private void search(Node n, float[] q, int k, int depth, DistanceFn dist, PriorityQueue<Neighbor> heap) {
        if (n == null) return;
        float dn = dist.apply(q, n.item.emb());
        if (heap.size() < k || dn < heap.peek().dist()) {
            heap.add(new Neighbor(dn, n.item.id()));
            if (heap.size() > k) heap.poll();
        }
        int ax = depth % dims;
        float diff = q[ax] - n.item.emb()[ax];
        Node closer = diff < 0 ? n.left : n.right;
        Node farther = diff < 0 ? n.right : n.left;
        search(closer, q, k, depth + 1, dist, heap);
        if (heap.size() < k || Math.abs(diff) < heap.peek().dist())
            search(farther, q, k, depth + 1, dist, heap);
    }
}
