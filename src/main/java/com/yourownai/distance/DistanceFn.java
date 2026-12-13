package com.yourownai.distance;

/** A distance function between two equal-length vectors (smaller = more similar). */
@FunctionalInterface
public interface DistanceFn {
    float apply(float[] a, float[] b);
}
