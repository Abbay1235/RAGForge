package com.yourownai.model;

/**
 * A (distance, id) pair returned by the search algorithms.
 * Natural ordering = smallest distance first (ties broken by id),
 * the same ordering as std::pair<float,int> in the original C++ code.
 */
public record Neighbor(float dist, int id) implements Comparable<Neighbor> {
    @Override
    public int compareTo(Neighbor o) {
        int c = Float.compare(dist, o.dist);
        return c != 0 ? c : Integer.compare(id, o.id);
    }
}
