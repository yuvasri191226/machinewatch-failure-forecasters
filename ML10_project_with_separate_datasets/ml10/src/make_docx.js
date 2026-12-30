const fs = require("fs");
const { Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell, ImageRun, WidthType, ShadingType, BorderStyle, AlignmentType, PageBreak, Footer, PageNumber, HeadingLevel } = require("docx");
const blocks = JSON.parse(fs.readFileSync("reports/report_blocks.json", "utf8"));
const F = "Arial", W = 9026; // A4 content width in DXA (1 inch margins)
const runs = (x, base = {}) => {
  const out = []; let b = false, i = false;
  for (const tok of x.split(/(<\/?b>|<\/?i>|<br\/>)/)) {
    if (tok === "<b>") b = true; else if (tok === "</b>") b = false; else if (tok === "<i>") i = true; else if (tok === "</i>") i = false;
    else if (tok === "<br/>") out.push(new TextRun({ break: 1 }));
    else if (tok) out.push(new TextRun({ text: tok.replace(/&amp;/g, "&").replace(/&lt;/g, "<").replace(/&gt;/g, ">"), bold: b || base.bold, italics: i || base.italics, font: F, size: base.size || 21, color: base.color }));
  }
  return out;
};
const line = { style: BorderStyle.SINGLE, size: 4, color: "C8D3E0" }, borders = { top: line, bottom: line, left: line, right: line };
const table = (bk) => {
  const tot = bk.widths ? bk.widths.reduce((a, c) => a + c, 0) : 0, n = bk.rows[0].length;
  const cw = bk.widths ? bk.widths.map(w => Math.round(w / tot * W)) : Array(n).fill(Math.floor(W / n));
  cw[cw.length - 1] += W - cw.reduce((a, c) => a + c, 0);
  return new Table({ width: { size: W, type: WidthType.DXA }, columnWidths: cw, rows: bk.rows.map((r, ri) => new TableRow({ tableHeader: bk.head && ri === 0, cantSplit: true, children: r.map((c, ci) => {
    const hd = bk.head && ri === 0;
    return new TableCell({ width: { size: cw[ci], type: WidthType.DXA }, borders, margins: { top: 60, bottom: 60, left: 90, right: 90 },
      shading: hd ? { fill: "0B1B33", type: ShadingType.CLEAR, color: "auto" } : undefined,
      children: [new Paragraph({ children: runs(c, { size: 17, bold: hd, color: hd ? "FFFFFF" : undefined }) })] });
  }) })) });
};
const kids = []; let pb = false;
for (const b of blocks) {
  if (b.t === "pb") { kids.push(new Paragraph({ children: [new PageBreak()] })); continue; }
  if (b.t === "title") kids.push(new Paragraph({ heading: HeadingLevel.TITLE, children: [new TextRun({ text: b.x, font: F })] }));
  else if (b.t === "h1") kids.push(new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun({ text: b.x, font: F })] }));
  else if (b.t === "h2") kids.push(new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun({ text: b.x, font: F })] }));
  else if (b.t === "cap") kids.push(new Paragraph({ spacing: { after: 160 }, children: runs(b.x, { size: 17, italics: true, color: "5B6B82" }) }));
  else if (b.t === "p") kids.push(new Paragraph({ spacing: { after: 120, line: 300 }, children: runs(b.x) }));
  else if (b.t === "table") { kids.push(table(b)); kids.push(new Paragraph({ spacing: { after: 80 }, children: [] })); }
  else if (b.t === "img") { const w = Math.round(b.w * 96 * 0.97); kids.push(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 80, after: 40 }, keepNext: true,
    children: [new ImageRun({ type: "png", data: fs.readFileSync(`reports/figures/${b.name}.png`), transformation: { width: w, height: Math.round(w * b.ar) }, altText: { title: b.name, description: b.name, name: b.name } })] })); }
}
const doc = new Document({
  creator: "YUVASRI S", title: "Workshop Machine Failure Forecaster (ML-10)",
  styles: { default: { document: { run: { font: F, size: 21 } },
    title: { run: { font: F, size: 48, bold: true, color: "0B1B33" }, paragraph: { spacing: { before: 0, after: 160 }, keepNext: true } },
    heading1: { run: { font: F, size: 30, bold: true, color: "0B1B33" }, paragraph: { spacing: { before: 280, after: 140 }, keepNext: true } },
    heading2: { run: { font: F, size: 23, bold: true, color: "0B1B33" }, paragraph: { spacing: { before: 200, after: 100 }, keepNext: true } } } },
  sections: [{ properties: { page: { size: { width: 11906, height: 16838 }, margin: { top: 1300, bottom: 1300, left: 1440, right: 1440 } } },
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.RIGHT, children: [new TextRun({ text: "ML-10 Workshop Machine Failure Forecaster | YUVASRI S | Team 5 | Page ", font: F, size: 16, color: "888888" }), new TextRun({ children: [PageNumber.CURRENT], font: F, size: 16, color: "888888" })] })] }) },
    children: kids }] });
Packer.toBuffer(doc).then(buf => { fs.writeFileSync("reports/final_report.docx", buf); console.log("docx", buf.length); });
