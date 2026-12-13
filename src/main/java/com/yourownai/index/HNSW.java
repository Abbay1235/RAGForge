package com.yourownai.index;

import com.yourownai.distance.DistanceFn;
import com.yourownai.model.Neighbor;
import com.yourownai.model.VectorItem;

import java.util.ArrayList;
import java.util.Collections;
import java.util.Comparator;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.PriorityQueue;
import java.util.Random;
import java.util.Set;

/**
 * HNSW - Hierarchical Navigable Small World graph (approximate nearest neighbours).
 *
 * Every vector gets a random top layer. Layer 0 holds all vectors with many links,
 * higher layers hold exponentially fewer vectors with longer-range links.
 * Search = greedy descent from the top layer, then a beam search (ef) on layer 0.
 *
 * Not thread-safe on its own; callers (VectorDB / DocumentDB) synchronise access.
 */
public class HNSW {

    private static final class Node {
        final VectorItem item;
        final int maxLyr;
        final List<List<Integer>> nbrs = new ArrayList<>();

        Node(VectorItem item, int maxLyr) {
            this.item = item;
            this.maxLyr = maxLyr;
            for (int i = 0; i <= maxLyr; i++) nbrs.add(new ArrayList<>());
        }
    }

    // ---- result types for the /hnsw-info endpoint ----
    public record NodeView(int id, String metadata, String category, int maxLyr) { }
    public record EdgeView(int src, int dst, int lyr) { }
    public record GraphInfo(int topLayer, int nodeCount, int[] nodesPerLayer, int[] edgesPerLayer,
                            List<NodeView> nodes, List<EdgeView> edges) { }

    private final Map<Integer, Node> graph = new HashMap<>();
    private final int m;          // max links per node on layers > 0
    private final int m0;         // max links per node on layer 0
    private final int efBuild;    // beam width while building
    private final double mL;      // level-generation factor
    private int topLayer = -1;
    private int entryPoint = -1;
    private final Random rng = new Random(42);

    public HNSW(int m, int efBuild) {
        this.m = m;
        this.m0 = 2 * m;
        this.efBuild = efBuild;
        this.mL = 1.0 / Math.log(m);
    }

    private int randLevel() {
        double u = 1.0 - rng.nextDouble(); // (0, 1] - avoids log(0)
        return (int) Math.floor(-Math.log(u) * mL);
    }

    /** Beam search on a single layer; returns up to ef nearest nodes, closest first. */
    private List<Neighbor> searchLayer(float[] q, int ep, int ef, int layer, DistanceFn dist) {
        Set<Integer> visited = new HashSet<>();
        PriorityQueue<Neighbor> candidates = new PriorityQueue<>();                          // min-heap
        PriorityQueue<Neighbor> found = new PriorityQueue<>(Comparator.reverseOrder());      // max-heap

        float d0 = dist.apply(q, graph.get(ep).item.emb());
        visited.add(ep);
        candidates.add(new Neighbor(d0, ep));
        found.add(new Neighbor(d0, ep));

        while (!candidates.isEmpty()) {
            Neighbor c = candidates.poll();
            if (found.size() >= ef && c.dist() > found.peek().dist()) break;
            Node cn = graph.get(c.id());
            if (layer >= cn.nbrs.size()) continue;
            for (int nid : cn.nbrs.get(layer)) {
                Node nn = graph.get(nid);
                if (nn == null || !visited.add(nid)) continue;
                float nd = dist.apply(q, nn.item.emb());
                if (found.size() < ef || nd < found.peek().dist()) {
                    candidates.add(new Neighbor(nd, nid));
                    found.add(new Neighbor(nd, nid));
                    if (found.size() > ef) found.poll();
                }
            }
        }
        List<Neighbor> res = new ArrayList<>(found);
        Collections.sort(res);
        return res;
    }

    private static List<Integer> selectNeighbours(List<Neighbor> cands, int maxM) {
        List<Integer> r = new ArrayList<>();
        for (int i = 0; i < Math.min(cands.size(), maxM); i++) r.add(cands.get(i).id());
        return r;
    }

    public void insert(VectorItem item, DistanceFn dist) {
        int id = item.id();
        int level = randLevel();
        Node node = new Node(item, level);
        graph.put(id, node);

        if (entryPoint == -1) {
            entryPoint = id;
            topLayer = level;
            return;
        }

        // 1) greedy descent through the layers above the new node's top layer
        int ep = entryPoint;
        for (int lc = topLayer; lc > level; lc--) {
            if (lc < graph.get(ep).nbrs.size()) {
                List<Neighbor> w = searchLayer(item.emb(), ep, 1, lc, dist);
                if (!w.isEmpty()) ep = w.get(0).id();
            }
        }

        // 2) from the node's top layer down to 0: beam search + connect bidirectionally
        for (int lc = Math.min(topLayer, level); lc >= 0; lc--) {
            List<Neighbor> w = searchLayer(item.emb(), ep, efBuild, lc, dist);
            int maxM = (lc == 0) ? m0 : m;
            List<Integer> selected = selectNeighbours(w, maxM);
            node.nbrs.set(lc, new ArrayList<>(selected));

            for (int nid : selected) {
                Node nn = graph.get(nid);
                if (nn == null) continue;
                while (nn.nbrs.size() <= lc) nn.nbrs.add(new ArrayList<>());
                List<Integer> conn = nn.nbrs.get(lc);
                conn.add(id);
                if (conn.size() > maxM) { // too many links: keep only the closest maxM
                    List<Neighbor> ds = new ArrayList<>();
                    for (int c : conn) {
                        Node cn = graph.get(c);
                        if (cn != null) ds.add(new Neighbor(dist.apply(nn.item.emb(), cn.item.emb()), c));
                    }
                    Collections.sort(ds);
                    conn.clear();
                    for (int i = 0; i < maxM && i < ds.size(); i++) conn.add(ds.get(i).id());
                }
            }
            if (!w.isEmpty()) ep = w.get(0).id();
        }

        if (level > topLayer) {
            topLayer = level;
            entryPoint = id;
        }
    }

    public List<Neighbor> knn(float[] q, int k, int ef, DistanceFn dist) {
        if (entryPoint == -1) return new ArrayList<>();
        int ep = entryPoint;
        for (int lc = topLayer; lc > 0; lc--) {
            if (lc < graph.get(ep).nbrs.size()) {
                List<Neighbor> w = searchLayer(q, ep, 1, lc, dist);
                if (!w.isEmpty()) ep = w.get(0).id();
            }
        }
        List<Neighbor> w = searchLayer(q, ep, Math.max(ef, k), 0, dist);
        return w.size() > k ? new ArrayList<>(w.subList(0, k)) : w;
    }

    public void remove(int id) {
        if (graph.remove(id) == null) return;
        for (Node nd : graph.values())
            for (List<Integer> layer : nd.nbrs)
                layer.removeIf(x -> x == id);
        if (entryPoint == id) { // pick the node with the highest layer as new entry point
            entryPoint = -1;
            topLayer = -1;
            for (Node nd : graph.values()) {
                if (nd.maxLyr > topLayer) {
                    topLayer = nd.maxLyr;
                    entryPoint = nd.item.id();
                }
            }
        }
    }

    public GraphInfo getInfo() {
        int maxL = Math.max(topLayer + 1, 1);
        int[] nodesPerLayer = new int[maxL];
        int[] edgesPerLayer = new int[maxL];
        List<NodeView> nodes = new ArrayList<>();
        List<EdgeView> edges = new ArrayList<>();

        for (Map.Entry<Integer, Node> e : graph.entrySet()) {
            int id = e.getKey();
            Node nd = e.getValue();
            nodes.add(new NodeView(id, nd.item.metadata(), nd.item.category(), nd.maxLyr));
            for (int lc = 0; lc <= nd.maxLyr && lc < maxL; lc++) {
                nodesPerLayer[lc]++;
                if (lc < nd.nbrs.size()) {
                    for (int nid : nd.nbrs.get(lc)) {
                        if (id < nid) { // count each undirected edge once
                            edgesPerLayer[lc]++;
                            edges.add(new EdgeView(id, nid, lc));
                        }
                    }
                }
            }
        }
        return new GraphInfo(topLayer, graph.size(), nodesPerLayer, edgesPerLayer, nodes, edges);
    }

    public int size() {
        return graph.size();
    }
}
