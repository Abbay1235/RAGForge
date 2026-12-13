@echo off
rem Compiles the project with plain javac (no Maven needed) and starts the server.
cd /d "%~dp0"
if not exist out mkdir out
javac -d out src\main\java\com\yourownai\*.java src\main\java\com\yourownai\model\*.java src\main\java\com\yourownai\distance\*.java src\main\java\com\yourownai\index\*.java src\main\java\com\yourownai\db\*.java src\main\java\com\yourownai\ollama\*.java src\main\java\com\yourownai\util\*.java src\main\java\com\yourownai\server\*.java
if errorlevel 1 (
  echo.
  echo Build FAILED. Is the JDK 17+ installed and on PATH?  Check:  javac -version
  exit /b 1
)
echo Build OK - starting server...
java -cp "out;src\main\resources" com.yourownai.Main
