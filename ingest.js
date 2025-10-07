// ingest.js — build vector index from /docs using OpenAI embeddings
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

function chunkText(text, maxChars = 900) {
  const chunks = [];
  for (let i = 0; i < text.length; i += maxChars) chunks.push(text.slice(i, i + maxChars));
  return chunks;
}

async function embedBatch(inputs) {
  const res = await fetch('https://api.openai.com/v1/embeddings', {
    method: 'POST',
    headers: {
      'Authorization': `Bearer ${OPENAI_API_KEY}`,
      'Content-Type': 'application/json'
    },
    body: JSON.stringify({ model: EMBED_MODEL, input: inputs })
  });
  if (!res.ok) throw new Error(`Embedding error: ${res.status} ${await res.text()}`);
  const json = await res.json();
  return json.data.map(d => d.embedding);
}

(async () => {
  if (!fs.existsSync(docsDir)) { console.error('❌ Put .md or .txt files in /docs'); process.exit(1); }
  if (!fs.existsSync(dataDir)) fs.mkdirSync(dataDir);

  const files = fs.readdirSync(docsDir).filter(f => /\.(md|txt)$/i.test(f));
  if (!files.length) { console.error('❌ No docs in /docs'); process.exit(1); }

  const records = [];
  for (const f of files) {
    const text = fs.readFileSync(path.join(docsDir, f), 'utf8');
    // group headings with following paragraph (better chunks)
    const parts = text.split(/\r?\n\s*\r?\n/).map(p => p.trim()).filter(Boolean);
    for (let i = 0; i < parts.length; i++) {
      const p = parts[i];
      const isHeading = /^\\?#{1,6}\s+/.test(p);
      const stripHead = s => s.replace(/^\\?#{1,6}\s+/, '');
      if (isHeading) {
        let body = '';
        if (i + 1 < parts.length && !/^\\?#{1,6}\s+/.test(parts[i + 1])) { body = parts[i + 1]; i++; }
        records.push({ id: `${f}#${records.length+1}`, text: `${stripHead(p)}\n${body}`.trim() });
      } else {
        records.push({ id: `${f}#${records.length+1}`, text: p });
      }
    }
  }

  // embed in batches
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
