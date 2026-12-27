import { copyFileSync, existsSync, mkdirSync, readFileSync, readdirSync, rmSync, writeFileSync } from "node:fs";
import { dirname, relative, resolve, sep } from "node:path";
import { fileURLToPath } from "node:url";

import MarkdownIt from "markdown-it";
import GithubSlugger from "github-slugger";
import { katex } from "@mdit/plugin-katex";
import { sections } from "./chapters.mjs";
import { comparisons } from "./benchmarks.mjs";

process.chdir(dirname(fileURLToPath(import.meta.url)));
const repo = "https://github.com/dainakai/RA3D";
const docs = resolve("../docs");
const version = readFileSync("../pyproject.toml","utf8").match(/^version = "([^"]+)"/m)[1];
if (!readFileSync("../src/ra3d/__init__.py","utf8").includes('__version__ = "' + version + '"') ||
    !readFileSync("../CITATION.cff","utf8").includes("version: " + version + "\n")) {
  throw Error("Release metadata disagree");
}
const root = resolve("dist");
const report = "comparison/";
const read = file => readFileSync(file, "utf8");
const write = (name, data) => {
  mkdirSync(dirname(resolve(root, name)), { recursive: true });
  writeFileSync(resolve(root, name), data);
};
const copy = (from, to) => {
  mkdirSync(dirname(resolve(root, to)), { recursive: true });
  copyFileSync(from, resolve(root, to));
};
const pages = Object.assign({}, ...Object.values(sections));
const source = id => resolve(docs, id + ".md");
const path = id => id === "index" ? "" : id + "/";
const routes = new Map(Object.keys(pages).map(id => [source(id), path(id)]));
for (const file of readdirSync(docs)) {
  if (file.endsWith(".md") && !routes.has(resolve(docs, file))) throw Error("Add to navigation: " + file);
}
const md = new MarkdownIt().use(katex, { throwOnError: true });
const esc = md.utils.escapeHtml;
const search = [];
const generated = new Map();
const addPage = (folder, html) => {
  generated.set(folder, html);
  write(folder + "index.html", html);
};

rmSync(root, { recursive: true, force: true });
for (const file of ["site.css", "site.js", "comparison.js", "demo.js", "mark.svg"]) copy(file, file);
for (const family of ["source-serif-4", "source-sans-3"]) {
  const base = "node_modules/@fontsource-variable/" + family;
  copy(`${base}/files/${family}-latin-wght-normal.woff2`, `fonts/${family}.woff2`);
  copy(base + "/LICENSE", `fonts/${family}-LICENSE.txt`);
}
copy("node_modules/katex/LICENSE", "fonts/katex-LICENSE.txt");
copy("node_modules/katex/dist/katex.min.css", "katex.min.css");
for (const file of readdirSync("node_modules/katex/dist/fonts")) {
  copy("node_modules/katex/dist/fonts/" + file, "fonts/" + file);
}
copy("../LICENSE", "LICENSE.txt");
for (const file of readdirSync(docs)) {
  if (/\.(?:json|svg|csv)$/.test(file)) copy(resolve(docs, file), "data/" + file);
}
const benchmark = comparisons(docs, read);
const demo = read("demo.html") + `<script type="application/json" id="demo-data">${JSON.stringify(JSON.parse(read("demo.json"))).replaceAll("<","\\u003c")}</script>`;

function header(prefix, active) {
  const link = (id, target, label) =>
    `<a ${active === id ? 'aria-current="page"' : ""} href="${prefix}${target}">${label}</a>`;
  return `<a href="#main" class="skip">Skip to content</a>
<header class="mast"><div class="mast-inner">
  <a class="wordmark" href="${prefix}"><img src="${prefix}mark.svg" width="33" height="33" alt="">RA3D</a>
  <nav aria-label="Main">${link("docs", "", "Guide")}${link("bench", report, "Compare")}</nav>
  <button class="search-open" type="button" aria-label="Search documentation"><svg width="17" height="17" viewBox="0 0 18 18" aria-hidden="true" fill="none" stroke="currentColor" stroke-width="1.6"><circle cx="7.2" cy="7.2" r="5.5"/><path d="m11.4 11.4 5 5"/></svg><span>Search</span><kbd>/</kbd></button>
  <a class="source" href="${repo}">GitHub ↗</a>
</div></header>
<dialog id="search-box" aria-label="Search documentation">
  <form method="dialog"><input aria-label="Search terms" type="search" placeholder="Search the manual" autocomplete="off"><button>Close</button></form>
  <div class="hits"></div>
</dialog>`;
}
function head(prefix, math = false) {
  return `<link rel="icon" href="${prefix}mark.svg">
  <link rel="stylesheet" href="${prefix}site.css">
  ${math ? `<link rel="stylesheet" href="${prefix}katex.min.css">` : ""}
  <script defer data-root="${prefix}" src="${prefix}site.js"></script>`;
}
function sidebar(current, prefix) {
  return Object.entries(sections).map(([group, links]) => `<h2>${group}</h2>${
    Object.entries(links).map(([id, title]) => `<a href="${prefix}${path(id)}" ${
      current === id ? 'aria-current="page"' : ""}>${esc(title)}</a>`).join("")
  }`).join("");
}
// Preserve source links in the Markdown checkout. Map paths outside the manual to GitHub.
function url(target, from, prefix) {
  if (/^(?:[a-z]+:|#)/i.test(target)) return target;
  const [name, anchor] = target.split("#");
  const file = resolve(dirname(from), name);
  const fragment = anchor ? "#" + anchor : "";
  if (routes.has(file)) return prefix + routes.get(file) + fragment;
  if (dirname(file) === docs && /\.(?:json|csv|svg)$/.test(file)) return prefix + "data/" + relative(docs, file) + fragment;
  if (!existsSync(file)) throw Error("Missing link " + target + " in " + from);
  const nameInRepo = relative(resolve(".."), file);
  if (nameInRepo.startsWith("..")) throw Error("Link outside repository " + name);
  return repo + "/blob/v" + version + "/" + nameInRepo + fragment;
}

for (const [id, label] of Object.entries(pages)) {
  const prefix = id === "index" ? "./" : "../";
  const from = source(id);
  const slugger = new GithubSlugger();
  const headings = [];
  const tokens = md.parse(read(from).replace("<!-- comparison -->", "COMPARISONPANEL").replace("<!-- demo -->", "DEMOFIGURE"), {});
  let entry;
  for (const [i, token] of tokens.entries()) {
    for (const part of token.children || []) {
      const key = part.type === "image" ? "src" : "href";
      if (part.attrGet(key)) part.attrSet(key, url(part.attrGet(key), from, prefix));
    }
    if (token.type === "heading_open") {
      const title = tokens[i+1].content.replaceAll("`", "");
      const slug = slugger.slug(tokens[i+1].children.map(t => t.content).join(""));
      token.attrSet("id", slug);
      headings.push({ slug, title, level: token.tag });
      entry = { page: label, title, url: path(id) + "#" + slug, text: "" };
      search.push(entry);
    } else if (entry && token.type === "inline" && !["COMPARISONPANEL", "DEMOFIGURE"].includes(token.content)) {
      entry.text += token.children.map(child => child.content).join("") + " ";
    }
  }
  const body = md.renderer.render(tokens, md.options, {})
    .replaceAll("<table>", '<div class="table-viewport" tabindex="0"><table>')
    .replaceAll("</table>", "</table></div>")
    .replace("<p>COMPARISONPANEL</p>", () => benchmark)
    .replace("<p>DEMOFIGURE</p>", () => demo);
  const title = headings[0].title;
  const wide = id === "index" || id === "comparison";
  const japanese = id.endsWith("-ja") || id === "comparison" || id === "index";
  const toc = headings.filter(h => h.level === "h2").map(h =>
    `<a href="#${h.slug}">${esc(h.title)}</a>`).join("");
  addPage(path(id), `<!doctype html>
<html lang="${japanese ? "ja" : "en"}"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>${esc(title)} · RA3D</title>
${head(prefix, body.includes('class="katex"'))}
</head><body class="manual">
${header(prefix, id === "comparison" ? "bench" : "docs")}
<div class="layout ${wide ? "first-page" : ""}">
  <nav class="chapters" aria-label="Documentation">
    <button class="menu-toggle" aria-expanded="false" aria-controls="chapter-list">Contents <span>${esc(label)}</span></button>
    <div id="chapter-list">${sidebar(id, prefix)}</div>
  </nav>
  <main id="main">
    <article>${body}</article>
    ${wide ? `<script defer src="${prefix}${id === "comparison" ? "comparison" : "demo"}.js"></script>` : ""}
    <footer><a href="${repo}/blob/main/${relative(resolve(".."), from)}">View source on GitHub</a><a href="#main">Back to top ↑</a></footer>
  </main>
  ${wide || !toc ? "" : `<nav class="toc" aria-label="On this page"><h2>On this page</h2>${toc}</nav>`}
</div></body></html>`);
}

write("search.json", JSON.stringify(search));

// Check generated relative links and fragments in the project subdirectory.
for (const [folder, html] of generated) {
  for (const [, ref] of html.matchAll(/\b(?:href|src)="([^"]+)"/g)) {
    if (/^(?:[a-z]+:|\/\/)/i.test(ref)) continue;
    const [path, anchor] = ref.split("#");
    const file = resolve(root, folder, decodeURIComponent(path));
    if (!(file === root || file.startsWith(root + sep)) || !existsSync(file)) throw Error(folder + " -> " + ref);
    const page = generated.get(relative(root, file) + (file === root ? "" : "/"));
    if (anchor && page && !page.includes(`id="${decodeURIComponent(anchor)}"`)) throw Error(folder + " broken anchor -> " + ref);
  }
}
console.log(`Built ${generated.size} pages and checked local links.`);
