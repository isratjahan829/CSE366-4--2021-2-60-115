// Builds the manuscript .docx from paper_content.js, the figures/ folder and build/docx_tables/*.csv
// Usage: node build_docx.js  (run from the build/ folder)
const fs = require('fs');
const path = require('path');
const {
  Document, Packer, Paragraph, TextRun, ImageRun, Table, TableRow, TableCell, WidthType, AlignmentType,
  HeadingLevel, BorderStyle, ShadingType, PageOrientation, Footer, PageNumber, SectionType, TableLayoutType, LevelFormat,
} = require('docx');

const ROOT = path.resolve(__dirname, '..');
const refs = JSON.parse(fs.readFileSync(path.join(__dirname, 'references.json'), 'utf8'));
const refText = Object.fromEntries(refs);
const content = require('./paper_content.js');

// ---- citation numbering in order of first appearance -------------------------------------------
const order = [];
function cite(text) {
  return text.replace(/\[@([^\]]+)\]/g, (_, keys) => {
    const nums = keys.split(',').map(k => k.trim().replace(/^@/, '')).map(k => {
      if (!refText[k]) throw new Error('unknown reference ' + k);
      if (!order.includes(k)) order.push(k);
      return order.indexOf(k) + 1;
    });
    // compress ranges 3,4,5 -> 3–5
    nums.sort((a, b) => a - b);
    const parts = []; let i = 0;
    while (i < nums.length) {
      let j = i; while (j + 1 < nums.length && nums[j + 1] === nums[j] + 1) j++;
      parts.push(j - i >= 2 ? `${nums[i]}–${nums[j]}` : nums.slice(i, j + 1).join(', '));
      i = j + 1;
    }
    return `[${parts.join(', ')}]`;
  });
}

const FONT = 'Times New Roman';
// inline markup: **bold**, *italic*, ^sup^, ~sub~
function runs(text, base = {}) {
  const out = [];
  const re = /(\*\*[^*]+\*\*|\*[^*]+\*|\^[^^]+\^|~[^~]+~)/g;
  let last = 0, m;
  while ((m = re.exec(text))) {
    if (m.index > last) out.push(new TextRun({ text: text.slice(last, m.index), font: FONT, ...base }));
    const t = m[0];
    if (t.startsWith('**')) out.push(new TextRun({ text: t.slice(2, -2), bold: true, font: FONT, ...base }));
    else if (t.startsWith('*')) out.push(new TextRun({ text: t.slice(1, -1), italics: true, font: FONT, ...base }));
    else if (t.startsWith('^')) out.push(new TextRun({ text: t.slice(1, -1), superScript: true, font: FONT, ...base }));
    else out.push(new TextRun({ text: t.slice(1, -1), subScript: true, font: FONT, ...base }));
    last = m.index + t.length;
  }
  if (last < text.length) out.push(new TextRun({ text: text.slice(last), font: FONT, ...base }));
  return out;
}

function para(text, opts = {}) {
  return new Paragraph({ children: runs(cite(text), opts.run || {}), alignment: opts.align || AlignmentType.JUSTIFIED,
    spacing: { after: 120, line: 276 }, indent: opts.indent, ...(opts.p || {}) });
}

function parseCSV(file) {
  const txt = fs.readFileSync(file, 'utf8').replace(/\r/g, '').trim();
  const rows = []; let row = [], cell = '', q = false;
  for (let i = 0; i < txt.length; i++) {
    const c = txt[i];
    if (q) { if (c === '"' && txt[i + 1] === '"') { cell += '"'; i++; } else if (c === '"') q = false; else cell += c; }
    else if (c === '"') q = true;
    else if (c === ',') { row.push(cell); cell = ''; }
    else if (c === '\n') { row.push(cell); rows.push(row); row = []; cell = ''; }
    else cell += c;
  }
  row.push(cell); rows.push(row);
  return rows;
}

const border = { style: BorderStyle.SINGLE, size: 4, color: '808080' };
const noBorder = { style: BorderStyle.NONE, size: 0, color: 'FFFFFF' };
function table(csvFile, widthDxa, opts = {}) {
  const rows = parseCSV(csvFile);
  const n = rows[0].length;
  const rel = opts.rel || Array(n).fill(1);
  const tot = rel.reduce((a, b) => a + b, 0);
  const widths = rel.map(r => Math.floor(widthDxa * r / tot));
  widths[n - 1] += widthDxa - widths.reduce((a, b) => a + b, 0);
  const size = opts.size || 16;
  const boldRows = opts.boldRows || [];
  return new Table({
    width: { size: widthDxa, type: WidthType.DXA }, columnWidths: widths, layout: TableLayoutType.FIXED,
    rows: rows.map((r, i) => new TableRow({
      tableHeader: i === 0,
      children: r.map((c, j) => new TableCell({
        width: { size: widths[j], type: WidthType.DXA },
        borders: { top: i === 0 ? border : noBorder, bottom: (i === 0 || i === rows.length - 1) ? border : noBorder,
                   left: noBorder, right: noBorder },
        shading: i === 0 ? { fill: 'EDEDED', type: ShadingType.CLEAR, color: 'auto' } : undefined,
        margins: { top: 30, bottom: 30, left: 60, right: 60 },
        children: [new Paragraph({ alignment: j === 0 || (opts.leftCols || []).includes(j) ? AlignmentType.LEFT : AlignmentType.CENTER,
          children: runs(c, { size, bold: i === 0 || boldRows.includes(i) }) })],
      })),
    })),
  });
}

function caption(text) {
  return new Paragraph({ children: runs(cite(text), { size: 18 }), alignment: AlignmentType.JUSTIFIED,
    spacing: { before: 80, after: 200 } });
}

function figure(file, widthIn, cap) {
  const buf = fs.readFileSync(path.join(ROOT, 'figures', file));
  const w = buf.readUInt32BE(16), h = buf.readUInt32BE(20);   // PNG IHDR
  const wpx = widthIn * 96, hpx = wpx * h / w;
  return [new Paragraph({ alignment: AlignmentType.CENTER, keepNext: true, spacing: { before: 120 },
    children: [new ImageRun({ type: 'png', data: buf, transformation: { width: wpx, height: hpx },
      altText: { title: file, description: cap.slice(0, 200), name: file } })] }), caption(cap)];
}

// ---- assemble ----------------------------------------------------------------------------------
const PORTRAIT_W = 11906, PORTRAIT_H = 16838, MARGIN = 1134;   // A4, 2 cm margins
const textW = PORTRAIT_W - 2 * MARGIN;
const sections = []; let cur = [];
const footer = { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER,
  children: [new TextRun({ children: [PageNumber.CURRENT], font: FONT, size: 18 })] })] }) };
function flush(landscape) {
  if (!cur.length) return;
  sections.push({ properties: { type: sections.length ? SectionType.NEXT_PAGE : undefined,
    page: { size: { width: PORTRAIT_W, height: PORTRAIT_H, orientation: landscape ? PageOrientation.LANDSCAPE : PageOrientation.PORTRAIT },
            margin: { top: MARGIN, bottom: MARGIN, left: MARGIN, right: MARGIN } } }, footers: footer, children: cur });
  cur = [];
}
let landscape = false;
for (const b of content) {
  if (b.landscape !== undefined) { flush(landscape); landscape = b.landscape; continue; }
  const W = landscape ? PORTRAIT_H - 2 * MARGIN : textW;
  if (b.title) cur.push(new Paragraph({ heading: HeadingLevel.TITLE, alignment: AlignmentType.CENTER, children: runs(b.title) }));
  else if (b.center) cur.push(para(b.center, { align: AlignmentType.CENTER, run: b.run || {} }));
  else if (b.h1) cur.push(new Paragraph({ heading: HeadingLevel.HEADING_1, children: runs(b.h1) }));
  else if (b.h2) cur.push(new Paragraph({ heading: HeadingLevel.HEADING_2, children: runs(b.h2) }));
  else if (b.p) cur.push(para(b.p));
  else if (b.abstract) cur.push(para(b.abstract, { run: { size: 21 } }));
  else if (b.bullets) b.bullets.forEach(t => cur.push(new Paragraph({ numbering: { reference: 'bul', level: 0 },
    children: runs(cite(t)), alignment: AlignmentType.JUSTIFIED, spacing: { after: 60, line: 276 } })));
  else if (b.fig) cur.push(...figure(b.fig, b.width || 6.4, b.caption));
  else if (b.table) {
    cur.push(new Paragraph({ keepNext: true, spacing: { before: 160, after: 80 }, children: runs(cite(b.caption), { size: 18 }) }));
    cur.push(table(path.join(__dirname, 'docx_tables', b.table), W, b));
    if (b.note) cur.push(new Paragraph({ spacing: { before: 40, after: 200 }, children: runs(cite(b.note), { size: 16, italics: false }) }));
    else cur.push(new Paragraph({ spacing: { after: 120 }, children: [] }));
  } else if (b.references) {
    order.forEach((k, i) => cur.push(new Paragraph({ children: runs(`[${i + 1}] ${refText[k]}`, { size: 18 }),
      indent: { left: 454, hanging: 454 }, spacing: { after: 60 }, alignment: AlignmentType.LEFT })));
  }
}
flush(landscape);

const unused = refs.map(r => r[0]).filter(k => !order.includes(k));
if (unused.length) console.log('WARNING unused references:', unused.join(', '));

const doc = new Document({
  creator: 'Authors', title: 'A Machine Learning Framework for Real-Time Patient Vital Signs Monitoring in Smart Healthcare Systems',
  styles: {
    default: { document: { run: { font: FONT, size: 22 } } },
    paragraphStyles: [
      { id: 'Title', name: 'Title', basedOn: 'Normal', run: { font: FONT, size: 34, bold: true },
        paragraph: { spacing: { before: 0, after: 200 }, alignment: AlignmentType.CENTER, keepNext: true } },
      { id: 'Heading1', name: 'Heading 1', basedOn: 'Normal', next: 'Normal', quickFormat: true,
        run: { font: FONT, size: 24, bold: true }, paragraph: { spacing: { before: 280, after: 120 }, keepNext: true, outlineLevel: 0 } },
      { id: 'Heading2', name: 'Heading 2', basedOn: 'Normal', next: 'Normal', quickFormat: true,
        run: { font: FONT, size: 22, bold: true, italics: true }, paragraph: { spacing: { before: 200, after: 100 }, keepNext: true, outlineLevel: 1 } },
    ],
  },
  numbering: { config: [{ reference: 'bul', levels: [{ level: 0, format: LevelFormat.BULLET, text: '•', alignment: AlignmentType.LEFT,
    style: { paragraph: { indent: { left: 567, hanging: 283 } } } }] }] },
  sections,
});
const out = path.join(ROOT, 'Vital_Signs_Monitoring_ML_Paper.docx');
Packer.toBuffer(doc).then(b => { fs.writeFileSync(out, b); console.log('wrote', out, order.length, 'references cited'); });
