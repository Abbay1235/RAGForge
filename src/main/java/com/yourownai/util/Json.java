package com.yourownai.util;

import java.util.ArrayList;
import java.util.List;
import java.util.Locale;

/**
 * Tiny dependency-free JSON helpers. The API only needs flat objects with a few
 * string / int / number-array fields, so a full JSON library is not required.
 */
public final class Json {
    private Json() { }

    /** Returns s as a quoted, escaped JSON string literal. */
    public static String quote(String s) {
        StringBuilder o = new StringBuilder(s.length() + 2).append('"');
        for (int i = 0; i < s.length(); i++) {
            char c = s.charAt(i);
            switch (c) {
                case '"'  -> o.append("\\\"");
                case '\\' -> o.append("\\\\");
                case '\n' -> o.append("\\n");
                case '\r' -> o.append("\\r");
                case '\t' -> o.append("\\t");
                case '\b' -> o.append("\\b");
                case '\f' -> o.append("\\f");
                default -> {
                    if (c < 0x20) o.append(String.format("\\u%04x", (int) c));
                    else o.append(c);
                }
            }
        }
        return o.append('"').toString();
    }

    /** Formats a float with a fixed number of decimals, always using '.' as separator. */
    public static String num(float v, int decimals) {
        return String.format(Locale.ROOT, "%." + decimals + "f", v);
    }

    /** [0.1000,0.2000,...] */
    public static String vec(float[] v) {
        StringBuilder sb = new StringBuilder("[");
        for (int i = 0; i < v.length; i++) {
            if (i > 0) sb.append(',');
            sb.append(num(v[i], 4));
        }
        return sb.append(']').toString();
    }

    /** Parses "0.1,0.2,0.3" into a float array; invalid tokens are skipped. */
    public static float[] parseFloats(String csv) {
        if (csv == null || csv.isBlank()) return new float[0];
        List<Float> out = new ArrayList<>();
        for (String t : csv.split(",")) {
            try {
                out.add(Float.parseFloat(t.trim()));
            } catch (NumberFormatException ignored) { }
        }
        float[] r = new float[out.size()];
        for (int i = 0; i < r.length; i++) r[i] = out.get(i);
        return r;
    }

    /** Position just after the ':' that follows "key", or -1 if the key is not present. */
    private static int valueStart(String body, String key) {
        String needle = "\"" + key + "\"";
        int from = 0;
        while (true) {
            int p = body.indexOf(needle, from);
            if (p < 0) return -1;
            int q = p + needle.length();
            while (q < body.length() && Character.isWhitespace(body.charAt(q))) q++;
            if (q < body.length() && body.charAt(q) == ':') {
                q++;
                while (q < body.length() && Character.isWhitespace(body.charAt(q))) q++;
                return q;
            }
            from = p + 1; // the text was a value, not a key - keep looking
        }
    }

    /** Extracts a JSON string field (handles \n, \", \\ and \\uXXXX escapes). Empty if missing. */
    public static String extractStr(String body, String key) {
        int p = valueStart(body, key);
        if (p < 0 || p >= body.length() || body.charAt(p) != '"') return "";
        p++;
        StringBuilder r = new StringBuilder();
        while (p < body.length()) {
            char c = body.charAt(p);
            if (c == '"') break;
            if (c == '\\' && p + 1 < body.length()) {
                p++;
                char e = body.charAt(p);
                switch (e) {
                    case 'n' -> r.append('\n');
                    case 'r' -> r.append('\r');
                    case 't' -> r.append('\t');
                    case 'b' -> r.append('\b');
                    case 'f' -> r.append('\f');
                    case 'u' -> {
                        if (p + 4 < body.length()) {
                            try {
                                r.append((char) Integer.parseInt(body.substring(p + 1, p + 5), 16));
                                p += 4;
                            } catch (NumberFormatException ex) {
                                r.append('u');
                            }
                        } else {
                            r.append('u');
                        }
                    }
                    default -> r.append(e); // covers \" \\ \/
                }
            } else {
                r.append(c);
            }
            p++;
        }
        return r.toString();
    }

    /** Extracts an integer field, or def if missing / not a number. */
    public static int extractInt(String body, String key, int def) {
        int p = valueStart(body, key);
        if (p < 0) return def;
        int e = p;
        if (e < body.length() && (body.charAt(e) == '-' || body.charAt(e) == '+')) e++;
        while (e < body.length() && Character.isDigit(body.charAt(e))) e++;
        try {
            return Integer.parseInt(body.substring(p, e));
        } catch (NumberFormatException ex) {
            return def;
        }
    }

    /**
     * Extracts the first flat number array that follows "key", e.g. "embedding":[...].
     * Also works for nested arrays like "embeddings":[[...]] (returns the first inner array).
     */
    public static float[] extractFloatArray(String body, String key) {
        int p = valueStart(body, key);
        if (p < 0 || p >= body.length() || body.charAt(p) != '[') return new float[0];
        while (p < body.length() && (body.charAt(p) == '[' || Character.isWhitespace(body.charAt(p)))) p++;
        int e = body.indexOf(']', p);
        if (e < 0) return new float[0];
        return parseFloats(body.substring(p, e));
    }
}
