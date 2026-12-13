#!/usr/bin/env bash
# Compiles the project with plain javac (no Maven needed) and starts the server.
set -e
cd "$(dirname "$0")"
mkdir -p out
javac -d out $(find src/main/java -name '*.java')
echo "Build OK - starting server..."
exec java -cp "out:src/main/resources" com.yourownai.Main
