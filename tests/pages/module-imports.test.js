import { expect, test } from "bun:test";
import { readFileSync, readdirSync } from "node:fs";

const siteUrl = new URL("../../site/", import.meta.url);
const sources = new Map(
  readdirSync(siteUrl)
    .filter((name) => name.endsWith(".js"))
    .map((name) => [name, readFileSync(new URL(name, siteUrl), "utf8")]),
);

// app.test.js runs the inspector's modules as one source, which hides a forgotten import.
test("every site script imports the shared functions and constants it uses", () => {
  const shared = new Map();
  for (const [name, source] of sources) {
    for (const [, kind, exported] of source.matchAll(/^export (?:async )?(function|const) (\w+)/gm)) {
      shared.set(exported, { from: name, kind });
    }
  }
  expect(shared.size).toBeGreaterThan(0);

  const missing = [];
  for (const [name, source] of sources) {
    const code = source.replace(/\/\*[\s\S]*?\*\/|^\s*\/\/.*$/gm, "");
    for (const [exported, { from, kind }] of shared) {
      const use = new RegExp(`(?<![.\\w])${exported}${kind === "function" ? "\\(" : "\\b(?!\\s*:)"}`);
      const body = code.replace(/^import [^;]*;$/gm, "");
      const imported = [...code.matchAll(/^import [^;]*;$/gm)].some(([line]) => new RegExp(`\\b${exported}\\b`).test(line));
      const declared = new RegExp(`\\b(?:function|const|let|var) ${exported}\\b`).test(body);
      if (use.test(body) && !imported && !declared) missing.push(`${name} uses ${exported} from ${from}`);
    }
  }
  expect(missing).toEqual([]);
});
