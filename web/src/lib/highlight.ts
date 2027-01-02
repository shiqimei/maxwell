// Syntax highlighting for trajectory code blocks: highlight.js core with only the languages agents use,
// loaded on first use so it stays out of the main bundle. Output is HTML-escaped by highlight.js.
import hljs from "highlight.js/lib/core";
import bash from "highlight.js/lib/languages/bash";
import c from "highlight.js/lib/languages/c";
import cpp from "highlight.js/lib/languages/cpp";
import diff from "highlight.js/lib/languages/diff";
import go from "highlight.js/lib/languages/go";
import java from "highlight.js/lib/languages/java";
import javascript from "highlight.js/lib/languages/javascript";
import json from "highlight.js/lib/languages/json";
import markdown from "highlight.js/lib/languages/markdown";
import python from "highlight.js/lib/languages/python";
import rust from "highlight.js/lib/languages/rust";
import sql from "highlight.js/lib/languages/sql";
import typescript from "highlight.js/lib/languages/typescript";
import xml from "highlight.js/lib/languages/xml";
import yaml from "highlight.js/lib/languages/yaml";

const langs = { bash, c, cpp, diff, go, java, javascript, json, markdown, python, rust, sql, typescript, xml, yaml };
for (const [name, def] of Object.entries(langs)) hljs.registerLanguage(name, def);
hljs.registerAliases(["sh", "shell", "zsh", "console"], { languageName: "bash" });
hljs.registerAliases(["py", "python3"], { languageName: "python" });
hljs.registerAliases(["js", "jsx", "mjs"], { languageName: "javascript" });
hljs.registerAliases(["ts", "tsx"], { languageName: "typescript" });
hljs.registerAliases(["html", "svg"], { languageName: "xml" });
hljs.registerAliases(["yml"], { languageName: "yaml" });
hljs.registerAliases(["md"], { languageName: "markdown" });
hljs.registerAliases(["c++", "cc", "h", "hpp"], { languageName: "cpp" });

const hl = (code: string, lang: string) => hljs.highlight(code, { language: lang, ignoreIllegals: true }).value;
const esc = (s: string) => s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");

const EXT: Record<string, string> = { py: "python", js: "javascript", mjs: "javascript", ts: "typescript", json: "json", c: "c", h: "c", cpp: "cpp", cc: "cpp", hpp: "cpp", go: "go", rs: "rust", sql: "sql", yaml: "yaml", yml: "yaml", sh: "bash", md: "markdown", java: "java", html: "xml" };

/** Language of a script embedded in a shell command, judged from the interpreter or target file name. */
function embeddedLang(head: string): string | null {
  if (/\bpython3?\b/.test(head)) return "python";
  if (/\bnode\b/.test(head)) return "javascript";
  if (/\b(sqlite3|psql|mysql)\b/.test(head)) return "sql";
  const ext = /\.([a-z]+)\b(?![\s\S]*\.[a-z]+\b)/i.exec(head)?.[1]?.toLowerCase();
  return (ext && EXT[ext]) || null;
}

/**
 * Agents run code through the shell: `python3 -c "…"` and heredocs (`cat > x.py <<'EOF'`). Bash alone would
 * colour the whole script as one string, so the embedded script is highlighted in its own language.
 */
function highlightShell(code: string): string {
  const inline = /^(\s*(?:python3?|node)\s+(?:-[a-zA-Z]+\s+)*-(?:c|e)\s+)(["'])([\s\S]*)\2(\s*)$/.exec(code);
  if (inline) {
    const lang = /node/.test(inline[1]) ? "javascript" : "python";
    const q = `<span class="hljs-string">${esc(inline[2])}</span>`;
    return hl(inline[1], "bash") + q + hl(inline[3], lang) + q + esc(inline[4]);
  }
  const doc = /^([\s\S]*?<<-?\s*(['"]?)([A-Za-z_]\w*)\2[^\n]*\n)([\s\S]*?\n)(\3[ \t]*)(\n[\s\S]*)?$/.exec(code);
  if (doc) {
    const lang = embeddedLang(doc[1]);
    const body = lang ? hl(doc[4], lang) : esc(doc[4]);
    return hl(doc[1], "bash") + body + `<span class="hljs-meta">${esc(doc[5])}</span>` + (doc[6] ? highlightShell(doc[6]) : "");
  }
  return hl(code, "bash");
}

/** Highlighted HTML, or null when the language is unknown (render as plain text). */
export function highlight(code: string, lang: string): string | null {
  const def = hljs.getLanguage(lang);
  if (!def) return null;
  if (def === hljs.getLanguage("bash")) return highlightShell(code);
  return hl(code, lang);
}
