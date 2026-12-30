// Builds the Word report from the result tables and figures.
//   node report/build_report.js <results dir> <figures dir> <text json> <out.docx>
// The numbers come from <results dir>/summary.json (experiments/summarize.py); the prose of the
// result sections comes from the text file, so a new run only needs a new summary and new text.
const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell, ImageRun, Header, Footer, AlignmentType,
  LevelFormat, HeadingLevel, BorderStyle, WidthType, ShadingType, PageNumber, ExternalHyperlink, TableLayoutType,
} = require("docx");

const [resDir, figDir, textFile, outFile] = process.argv.slice(2);
const S = JSON.parse(fs.readFileSync(path.join(resDir, "summary.json"), "utf8"));
const T = JSON.parse(fs.readFileSync(textFile, "utf8"));
for (const [k, v] of Object.entries(T.tables || {})) S.tables[k] = v; // tables written by hand (statements, links, setup)
const FONT = "Arial";
const W = 9026; // A4 content width with 1 inch margins, in DXA
let figNo = 0, tabNo = 0;

function runs(text, base = {}) {
  // **bold**, *italic* and [label](url) inside a paragraph
  const out = [];
  const re = /(\*\*[^*]+\*\*|(?<![\w*])\*(?!\s)[^*]+\*|`[^`]+`|\[[^\]]+\]\([^)]+\))/g;  // 'g*' is notation, not the start of italics
  let last = 0, m;
  while ((m = re.exec(text)) !== null) {
    if (m.index > last) out.push(new TextRun({ text: text.slice(last, m.index), font: FONT, ...base }));
    const tok = m[0];
    if (tok.startsWith("**")) out.push(new TextRun({ text: tok.slice(2, -2), bold: true, font: FONT, ...base }));
    else if (tok.startsWith("*")) out.push(new TextRun({ text: tok.slice(1, -1), italics: true, font: FONT, ...base }));
    else if (tok.startsWith("`")) out.push(new TextRun({ text: tok.slice(1, -1), ...base, font: "Courier New", size: (base.size || 22) - 2 }));
    else {
      const mm = /\[([^\]]+)\]\(([^)]+)\)/.exec(tok);
      out.push(new ExternalHyperlink({ link: mm[2], children: [new TextRun({ text: mm[1], style: "Hyperlink", font: FONT, ...base })] }));
    }
    last = m.index + tok.length;
  }
  if (last < text.length) out.push(new TextRun({ text: text.slice(last), font: FONT, ...base }));
  return out;
}
const H1 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun({ text: t, font: FONT })] });
const H2 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun({ text: t, font: FONT })] });
const P = (t) => new Paragraph({ spacing: { after: 120, line: 288 }, alignment: AlignmentType.JUSTIFIED, children: runs(t) });
const B = (t) => new Paragraph({ numbering: { reference: "bullets", level: 0 }, spacing: { after: 60, line: 276 }, children: runs(t) });
const N = (t) => new Paragraph({ numbering: { reference: "numbers", level: 0 }, spacing: { after: 60, line: 276 }, children: runs(t) });
const EQ = (t) => new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 60, after: 120 }, children: [new TextRun({ text: t, font: "Cambria Math", size: 22 })] });

function caption(kind, text) {
  const no = kind === "Figure" ? ++figNo : ++tabNo;
  return new Paragraph({
    alignment: AlignmentType.CENTER, spacing: { before: kind === "Table" ? 200 : 60, after: kind === "Table" ? 80 : 220 }, keepNext: kind === "Table",
    children: [new TextRun({ text: `${kind} ${no}. `, bold: true, font: FONT, size: 19 }), ...runs(text, { size: 19 })],
  });
}

function figure(file, text, widthPx = 600) {
  const data = fs.readFileSync(path.join(figDir, file));
  const w = data.readUInt32BE(16), h = data.readUInt32BE(20); // PNG header
  return [
    new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 160 }, keepNext: true,
      children: [new ImageRun({ type: "png", data, transformation: { width: widthPx, height: Math.round((widthPx * h) / w) },
        altText: { title: text, description: text, name: file } })] }),
    caption("Figure", text),
  ];
}

const border = { style: BorderStyle.SINGLE, size: 4, color: "BFBFBF" };
const borders = { top: border, bottom: border, left: border, right: border };
function cell(text, width, opts = {}) {
  return new TableCell({
    width: { size: width, type: WidthType.DXA }, borders,
    shading: opts.head ? { fill: "E8EEF7", type: ShadingType.CLEAR, color: "auto" } : undefined,
    margins: { top: 50, bottom: 50, left: 80, right: 80 },
    children: [new Paragraph({ alignment: opts.left ? AlignmentType.LEFT : AlignmentType.CENTER,
      children: runs(String(text), { size: opts.size || 16, bold: !!opts.head }) })],
  });
}
function rawTable(header, rows, weights, size) {
  const total = weights.reduce((a, b) => a + b, 0);
  const widths = weights.map((x) => Math.floor((W * x) / total));
  widths[widths.length - 1] += W - widths.reduce((a, b) => a + b, 0);
  return new Table({
    width: { size: W, type: WidthType.DXA }, columnWidths: widths, layout: TableLayoutType.FIXED,
    rows: [new TableRow({ tableHeader: true, cantSplit: true, children: header.map((h, i) => cell(h, widths[i], { head: true, size })) }),
      ...rows.map((r) => new TableRow({ cantSplit: true, children: r.map((c, i) => cell(c, widths[i], { left: i === 0 && isNaN(Number(String(c).replace(/[,%\s]/g, ""))), size })) }))],
  });
}
// A table of summary.json: optional column selection (by header) and row filter.
function sumTable(key, opts = {}) {
  const t = S.tables[key];
  if (!t) return [P(`*Table "${key}" is not available in this run.*`)];
  let idx = t.header.map((_, i) => i);
  if (opts.cols) idx = opts.cols.map((h) => { const i = t.header.indexOf(h); if (i < 0) throw new Error(`no column ${h} in ${key}`); return i; });
  let rows = t.rows;
  if (opts.filter) rows = rows.filter(opts.filter);
  const header = idx.map((i) => (opts.rename && opts.rename[t.header[i]]) || t.header[i]);
  const weights = opts.weights || idx.map((i, j) => (j === 0 ? 1.7 : 1));
  const out = [caption("Table", opts.title || t.title), rawTable(header, rows.map((r) => idx.map((i) => r[i])), weights, opts.size)];
  const note = opts.note !== undefined ? opts.note : t.note;
  out.push(new Paragraph({ spacing: { after: 200 }, children: note ? runs(note, { size: 17, italics: true }) : [] }));
  return out;
}
const kv = (rows, weights = [1, 2.6]) => rawTable(rows[0], rows.slice(1), weights, 18);
const section = (key) => (T[key] || [`[${key}]`]).map((t) => (t.startsWith("- ") ? B(t.slice(2)) : t.startsWith("# ") ? H2(t.slice(2)) : P(t)));

const children = [
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 60 }, children: [new TextRun({ text: "Big Data Analytics: Project Report", font: FONT, size: 24, color: "555555" })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 100 }, children: [new TextRun({ text: "Distributed Incremental Dense-Subgraph Maintenance", font: FONT, size: 38, bold: true })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 240 }, children: [new TextRun({ text: "DSpade: partition-aware incremental peeling on Apache Spark with a proved approximation bound", font: FONT, size: 24 })] }),
  kv([["Item", "Details"], ...T.title_block], [1, 2.6]),
  new Paragraph({ spacing: { after: 200 }, children: [] }),

  H1("1. Problem ID"),
  kv([["Field", "BD-32"], ...T.problem_table], [1, 3.2]),
  new Paragraph({ spacing: { after: 120 }, children: [] }),
  ...section("problem"),

  H1("2. Methodology"),
  H2("2.1 Block diagram"),
  ...figure("architecture.png", T.fig_architecture, 600),
  H2("2.2 Description"),
  ...section("method_model"),
  EQ("f(S) = Σ a(u) + Σ c(u,v),    g(S) = f(S) / |S|,    w(u, S) = a(u) + Σ c(u,v) over neighbours v in S"),
  ...section("method_steps"),
  H2("2.3 Approximation bound"),
  ...section("method_bound"),
  ...sumTable("bound_statements", { weights: [0.9, 3.4, 1.7], size: 17 }),
  H2("2.4 Implementation"),
  ...section("method_impl"),

  H1("3. Datasets"),
  ...section("data_intro"),
  ...sumTable("dataset_links", { weights: [1.1, 2.6, 2.2], size: 17 }),
  ...sumTable("datasets", { weights: [1.6, 1, 1, 1, 1, 1.1, 0.9] }),
  H2("3.1 Description"),
  ...section("data_desc"),
  H2("3.2 Preprocessing"),
  ...section("data_prep"),

  H1("4. Experimental setup"),
  ...section("setup_intro"),
  ...sumTable("setup", { weights: [1, 2.7], size: 17 }),
  ...section("setup_metrics"),

  H1("5. Results and discussion"),
  H2("5.1 Reproduction of Spade on one machine"),
  ...section("res_reproduce"),
  ...sumTable("reproduce", { cols: ["Dataset", "Scheme", "Static peel (ms)", "Inc., batch 1 (us/edge)", "Speed-up, batch 1", "Speed-up, batch 100", "Speed-up, batch 10,000", "Density difference to static"],
    rename: { "Inc., batch 1 (us/edge)": "Incremental, 1 edge (µs)" }, weights: [1.6, 0.8, 1, 1.1, 1, 1, 1.1, 1.1] }),
  ...figure("reproduce_speedup.png", T.fig_reproduce),
  H2("5.2 Error against exact peeling"),
  ...section("res_accuracy"),
  ...sumTable("accuracy_budget", { weights: [1.6, 0.8, 1, 1, 1, 0.9, 1, 1.1] }),
  ...figure("accuracy_budget.png", T.fig_accuracy_budget),
  ...section("res_accuracy2"),
  ...sumTable("accuracy_k", { weights: [1.6, 0.6, 0.9, 1.2, 0.9, 1.2, 0.9] }),
  ...figure("accuracy_partitions.png", T.fig_accuracy_k),
  ...sumTable("accuracy_partitioner", { weights: [1.6, 0.8, 1, 0.9, 1.1, 0.9, 1] }),
  H2("5.3 The bound in practice"),
  ...section("res_bound"),
  ...sumTable("checks", { weights: [3.6, 0.7, 0.8], size: 17 }),
  ...figure("certificate.png", T.fig_certificate),
  ...figure("communication.png", T.fig_communication),
  H2("5.4 Update latency"),
  ...section("res_latency"),
  ...sumTable("latency", { cols: ["Dataset", "Batch (edges)", "Static re-peel", "Incremental, one machine", "DSpade, partitions in turn", "DSpade, partitions in parallel", "DSpade on Spark (local)", "Static / DSpade parallel"],
    weights: [1.6, 0.9, 0.9, 1.1, 1.1, 1.1, 1, 1] }),
  ...figure("latency.png", T.fig_latency),
  H2("5.5 Scalability"),
  ...section("res_scalability"),
  ...sumTable("scalability", { cols: ["Edges", "k", "Static re-peel", "Incremental, one machine", "DSpade, in turn", "DSpade, in parallel", "Local work, all partitions", "Slowest partition"],
    weights: [1.2, 0.5, 1, 1.1, 1, 1, 1.1, 1] }),
  ...figure("scalability.png", T.fig_scalability),
  ...sumTable("cores", { weights: [1.2, 0.8, 1, 1.3, 1] }),
  ...sumTable("graphframes", { weights: [1, 3, 0.9, 0.9, 1, 0.8, 0.8] }),
  ...section("res_scalability2"),
  H2("5.6 Detection quality"),
  ...section("res_detection"),
  ...sumTable("detection", { weights: [1.6, 0.8, 1.5, 0.8, 0.9, 0.8, 0.7, 1] }),
  ...figure("detection_f1.png", T.fig_detection),
  H2("5.7 Streaming job and alert store"),
  ...section("res_streaming"),
  ...sumTable("streaming", { cols: ["Dataset", "Micro-batches", "Edges per batch", "Batch, mean (s)", "Batch, p95 (s)", "Alert sink (ms)", "Alerts written", "Sink"],
    weights: [1.6, 0.9, 1, 1, 1, 0.9, 0.9, 1.4] }),
  H2("5.8 Supervised detectors trained on Kaggle"),
  ...section("res_training"),
  ...sumTable("training", { cols: ["Task", "Model", "Features", "F1 (mean ± sd)", "Precision", "Recall", "PR-AUC", "Fit (s)"], weights: [1, 1, 1.5, 1.4, 0.9, 0.8, 0.8, 0.7] }),
  ...figure("training_f1.png", T.fig_training, 560),
  ...section("res_training2"),
  H2("5.9 Summary against the objectives"),
  ...sumTable("objectives", { weights: [1.5, 3.4], size: 17 }),

  H1("6. Limitations"),
  ...section("limitations"),

  H1("7. Conclusion"),
  ...section("conclusion"),

  H1("8. GitHub repository and committed version"),
  kv([["Item", "Value"], ...T.repo_table], [1, 2.8]),
  new Paragraph({ spacing: { after: 120 }, children: [] }),
  ...section("repo"),

  H1("References"),
  ...T.references.map((r) => N(r)),
];

const doc = new Document({
  creator: "BD-32 project team", title: "BD-32: Distributed Incremental Dense-Subgraph Maintenance",
  styles: {
    default: { document: { run: { font: FONT, size: 22 } } },
    paragraphStyles: [
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { size: 30, bold: true, font: FONT, color: "1F3864" }, paragraph: { spacing: { before: 360, after: 160 }, outlineLevel: 0, keepNext: true } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { size: 25, bold: true, font: FONT, color: "1F3864" }, paragraph: { spacing: { before: 240, after: 120 }, outlineLevel: 1, keepNext: true } },
    ],
  },
  numbering: { config: [
    { reference: "bullets", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 560, hanging: 280 } } } }] },
    { reference: "numbers", levels: [{ level: 0, format: LevelFormat.DECIMAL, text: "[%1]", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 620, hanging: 620 } } } }] },
  ] },
  sections: [{
    properties: { page: { size: { width: 11906, height: 16838 }, margin: { top: 1440, right: 1440, bottom: 1440, left: 1440 } } },
    headers: { default: new Header({ children: [new Paragraph({ alignment: AlignmentType.RIGHT, children: [new TextRun({ text: "BD-32: Distributed Incremental Dense-Subgraph Maintenance", font: FONT, size: 16, color: "777777" })] })] }) },
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ text: "Page ", font: FONT, size: 16, color: "777777" }), new TextRun({ children: [PageNumber.CURRENT], font: FONT, size: 16, color: "777777" })] })] }) },
    children,
  }],
});
Packer.toBuffer(doc).then((buf) => { fs.writeFileSync(outFile, buf); console.log(outFile, buf.length, "bytes", `figures ${figNo}, tables ${tabNo}`); });
