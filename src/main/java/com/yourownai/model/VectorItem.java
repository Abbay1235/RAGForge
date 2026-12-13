package com.yourownai.model;

/** One vector stored in the database (id, description, category, embedding). */
public record VectorItem(int id, String metadata, String category, float[] emb) { }
