// Build a single self-contained React page from the same component as the workbench.
import { build } from "esbuild";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
const frontend = path.dirname(fileURLToPath(import.meta.url));
const root = path.resolve(frontend, "../..");
const results = path.join(
  root,
  "repro",
  "history5",
  "04_实验结果与图表",
);
const preview = process.argv.includes("--preview");
const location = preview ? path.join(root, "work", "layout-preview") : results;
const file = (name) =>
  JSON.parse(fs.readFileSync(path.join(location, name), "utf8"));
const feed = JSON.stringify({
  summary: file("five_summary.json"),
  cases: file("five_explorer.json"),
  csv: "data:text/csv;base64," + fs.readFileSync(path.join(results, "five_metrics.csv")).toString("base64"),
}).replaceAll("<", "\\u003c");
const style = fs.readFileSync(path.join(frontend, "style.css"), "utf8");
const { outputFiles } = await build({
  stdin: {
    contents:
      'import {createRoot} from "react-dom/client";import TeamStudy from "./TeamStudy";const saved=JSON.parse(document.getElementById("records").textContent);createRoot(document.getElementById("app")).render(<TeamStudy saved={saved}/>);',
    resolveDir: frontend,
    loader: "tsx",
  },
  bundle: true,
  minify: true,
  write: false,
  jsx: "automatic",
  legalComments: "inline",
  target: "es2020",
  define: { "process.env.NODE_ENV": '"production"' },
});
const body = outputFiles[0].text.replaceAll("</script", "<\\/script");
const html =
  '<!doctype html><html lang="zh-CN"><head><meta charset="UTF-8"><meta name="viewport" content="width=device-width, initial-scale=1"><meta http-equiv="Content-Security-Policy" content="default-src \'none\'; style-src \'unsafe-inline\'; script-src \'unsafe-inline\'; img-src data:"><title>PrivFlow 5 · 五角色实验复核</title><style>' +
  style +
  "body{margin:0}.ribbon{padding:15px 5%;background:#0d4b4b;display:flex;align-items:center;justify-content:space-between;gap:16px;color:white;flex-wrap:wrap}.ribbon strong{font-size:20px}.ribbon a{color:#9ef1dd;text-decoration:none}.ribbon small{color:#c5dcee}.ant-app article{max-width:1200px}.desc{margin:9px 0 22px}.switch{width:fit-content}.team5 select{background-color:white}.foot{font-size:13px;margin:15px 2px}.foot a{color:#08776b}.team5 .line{min-width:0}.team5 .scroll{max-width:100%}.team5 .link{font-weight:500}@media(max-width:650px){.ribbon small{display:none}}" +
  '</style></head><body class="ant-app"><div class="ribbon"><strong>PrivFlow 5　<small>五角色实验</small></strong><a href="index.html">返回工作台 ↗</a></div><article><h1>' +
  (preview ? "开发预览 · 不完整记录" : "同一张报销单，三种协作配置") +
  '</h1><p class="desc">本页读取保存的本机实测，只做离线筛选，不启动模型。按申请编号可定位原始轨迹。</p><div id="app"></div><p class="foot"><a href="index.html">离线工作台</a>　·　<a href="../repro/history5/04_实验结果与图表/five_traces.jsonl">逐笔轨迹</a>　·　<a href="../repro/history5/02_文献调研与设计方案/五角色增量实验协议.md">实验协议</a>　·　<a href="index.html#history">原版三角色实验</a></p></article><script id="records" type="application/json">' +
  feed +
  "</script><script>" +
  body +
  "</script></body></html>";
const target = preview
  ? path.join(root, "work", "layout-preview", "index.html")
  : path.join(root, "demo", "history.html");
fs.writeFileSync(target, html);
console.log("Standalone S5", Buffer.byteLength(html), "bytes");
