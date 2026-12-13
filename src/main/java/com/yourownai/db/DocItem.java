package com.yourownai.db;

/** One stored document chunk with its real (e.g. 768-D) embedding. */
public record DocItem(int id, String title, String text, float[] emb) { }
