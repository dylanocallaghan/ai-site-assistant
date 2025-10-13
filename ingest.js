// ingest.js — build vector index from /docs (.md, .txt, .pdf*) using OpenAI embeddings
// *PDFs are optional. If pdf-parse isn't installed, PDFs are skipped with a warning.
require('dotenv').config();
const fs = require('fs');
const path = require('path');

const OPENAI_API_KEY = process.env.OPENAI_API_KEY;
const EMBED_MODEL = process.env.OPENAI_EMBED_MODEL || 'text-embedding-3-small';

if (!OPENAI_API_KEY) {
  console.error('❌ Missing OPENAI_API_KEY in .env');
  process.exit(1);
}

const docsDir = path.join(__dirname, 'docs');
const dataDir = path.join(__dirname, 'data');
const outPath = path.join(dataDir, 'index.json');

// ---- utils ----
function normalizeWhitespace(s = '') {
  return s.replace(/\r/g, '')
    .replace(/[ \t]+\n/g, '\n')
    .replace(/\n{3,}/g, '\n\n')
    .trim();
}

function chunkText(text, maxChars = 900) {
  const out = [];
  const paras = normalizeWhitespace(text).split(/\n\s*\n/).filter(Boolean);
  let buf = '';
  for (const p of paras) {
    if (!buf) {
      if (p.length <= maxChars) buf = p;
      else for (let i = 0; i < p.length; i += maxChars) out.push(p.slice(i, i + maxChars));
      continue;
    }
    if ((buf + '\n\n' + p).length <= maxChars) {
      buf = buf + '\n\n' + p;
    } else {
      out.push(buf);
      if (p.length <= maxChars) buf = p;
      else { for (let i = 0; i < p.length; i += maxChars) out.push(p.slice(i, i + maxChars)); buf = ''; }
    }
  }
  if (buf) out.push(buf);
  return out;
}

// Lazy loader for pdf-parse (only if a .pdf is actually present)
let _pdfParse = null, _pdfTried = false;
function getPdfParse() {
  if (_pdfTried) return _pdfParse;
  _pdfTried = true;
  try {
    const mod = require('pdf-parse');
    _pdfParse = (typeof mod === 'function') ? mod : (mod && typeof mod.default === 'function' ? mod.default : null);
  } catch {}
  if (!_pdfParse) {
    try {
      const mod2 = require('pdf-parse/lib/pdf-parse.js');
      if (typeof mod2 === 'function') _pdfParse = mod2;
    } catch {}
  }
  return _pdfParse; // may be null
}

async function readFileAsText(fullPath) {
  const ext = path.extname(fullPath).toLowerCase();
  if (ext === '.md' || ext === '.txt') {
    return fs.readFileSync(fullPath, 'utf8');
  }
  if (ext === '.pdf') {
    const pdfParse = getPdfParse();
    if (!pdfParse) {
      console.warn(`⚠️  Skipping PDF (pdf-parse not installed): ${path.basename(fullPath)}. Run "npm i pdf-parse" to enable.`);
      return '';
    }
    const buf = fs.readFileSync(fullPath);
    const res = await pdfParse(buf);
    return res.text || '';
  }
  return '';
}

async function embedBatch(inputs) {
  const res = await fetch('https://api.openai.com/v1/embeddings', {
    method: 'POST',
    headers: { Authorization: `Bearer ${OPENAI_API_KEY}`, 'Content-Type': 'application/json' },
    body: JSON.stringify({ model: EMBED_MODEL, input: inputs })
  });
  if (!res.ok) throw new Error(`Embedding error: ${res.status} ${await res.text()}`);
  const json = await res.json();
  return json.data.map(d => d.embedding);
}

// ---- main ----
(async () => {
  if (!fs.existsSync(docsDir)) { console.error('❌ Put .md/.txt/.pdf files into /docs'); process.exit(1); }
  if (!fs.existsSync(dataDir)) fs.mkdirSync(dataDir);

  const files = fs.readdirSync(docsDir).filter(f => /\.(md|txt|pdf)$/i.test(f));
  if (!files.length) { console.error('❌ No supported files in /docs'); process.exit(1); }

  const records = [];
  for (const f of files) {
    const full = path.join(docsDir, f);
    const raw = await readFileAsText(full);
    const text = normalizeWhitespace(raw);
    if (!text) { console.warn(`(skip empty) ${f}`); continue; }

    if (/\.md$/i.test(f)) {
      // Merge headings with following paragraph for better QA chunks
      const parts = text.split(/\n\s*\n/).map(p => p.trim()).filter(Boolean);
      const isHeading = p => /^\\?#{1,6}\s+/.test(p);
      const stripHeading = p => p.replace(/^\\?#{1,6}\s+/, '');
      for (let i = 0; i < parts.length; i++) {
        const p = parts[i];
        if (isHeading(p)) {
          let body = '';
          if (i + 1 < parts.length && !isHeading(parts[i + 1])) { body = parts[i + 1]; i++; }
          const merged = `${stripHeading(p)}\n${body}`.trim();
          for (const ch of chunkText(merged)) records.push({ id: `${f}#${records.length + 1}`, text: ch });
        } else {
          for (const ch of chunkText(p)) records.push({ id: `${f}#${records.length + 1}`, text: ch });
        }
      }
    } else {
      // txt / pdf
      for (const ch of chunkText(text)) records.push({ id: `${f}#${records.length + 1}`, text: ch });
    }
  }

  if (!records.length) { console.error('❌ No text extracted (are PDFs scanned images?)'); process.exit(1); }

  const batchSize = 50;
  const out = [];
  for (let i = 0; i < records.length; i += batchSize) {
    const batch = records.slice(i, i + batchSize).map(r => r.text);
    const embs = await embedBatch(batch);
    for (let j = 0; j < embs.length; j++) {
      out.push({ id: records[i + j].id, text: records[i + j].text, embedding: embs[j] });
    }
    console.log(`Embedded ${Math.min(i + batchSize, records.length)}/${records.length}`);
  }

  fs.writeFileSync(outPath, JSON.stringify(out));
  console.log(`✅ Wrote ${outPath} (${out.length} chunks)`);
})();
