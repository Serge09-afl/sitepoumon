// Copie les fichiers WebAssembly d'onnxruntime-web dans public/ort/
// (le navigateur les charge depuis le site lui-même, sans CDN externe).
import { cpSync, mkdirSync, existsSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const racine = join(dirname(fileURLToPath(import.meta.url)), "..");
const source = join(racine, "node_modules", "onnxruntime-web", "dist");
const cible = join(racine, "public", "ort");
const fichiers = ["ort.wasm.min.js", "ort-wasm-simd-threaded.mjs", "ort-wasm-simd-threaded.wasm"];

mkdirSync(cible, { recursive: true });
for (const f of fichiers) {
  const src = join(source, f);
  if (!existsSync(src)) throw new Error(`Fichier introuvable : ${src} (lancez d'abord « npm install »)`);
  cpSync(src, join(cible, f));
}
console.log("onnxruntime-web : fichiers copiés dans public/ort");
