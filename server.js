// server.js — API mode (RAG with OpenAI). Uses embeddings index + GPT-4o-mini.
require('dotenv').config();
const express = require('express');
const cors = require('cors');
const fs = require('fs');
const path = require('path');

const app = express();
app.use(cors());
app.use(express.json());

const {
  OPENAI_API_KEY,
  OPENAI_CHAT_MODEL = 'gpt-4o-mini',
  OPENAI_EMBED_MODEL = 'text-embedding-3-small',
  PORT = 8080
} = process.env;

const dataDir = path.join(__dirname, 'data');
const indexPath = path.join(dataDir, 'index.json');
let INDEX = [];
try {
  if (fs.existsSync(indexPath)) {
    INDEX = JSON.parse(fs.readFileSync(indexPath, 'utf8'));
    console.log(`Loaded index with ${INDEX.length} chunks`);
  } else {
    console.warn('No data/index.json found. Run: npm run ingest');
  }
} catch (e) {
  console.error('Failed to load index:', e);
}

function cleanMarkdown(s='') {
  return s.replace(/^#{1,6}\s*/gm, '').replace(/\\([#&])/g, '$1').trim();
}
function cosine(a, b) {
  let dot = 0, na = 0, nb = 0;
  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i]; na += a[i] * a[i]; nb += b[i] * b[i];
  }
  return dot / (Math.sqrt(na) * Math.sqrt(nb) + 1e-8);
}
async function embedText(text) {
  const res = await fetch('https://api.openai.com/v1/embeddings', {
    method: 'POST',
    headers: { 'Authorization': `Bearer ${OPENAI_API_KEY}`, 'Content-Type':'application/json' },
    body: JSON.stringify({ model: OPENAI_EMBED_MODEL, input: text })
  });
  if (!res.ok) throw new Error(`Embed failed: ${res.status} ${await res.text()}`);
  const json = await res.json();
  return json.data[0].embedding;
}
async function chatWithContext(question, topContext) {
  const system = `You are a concise website assistant for property/SME sites.
Answer ONLY from the provided context. If unsure or if policy varies, say what we know
and suggest leaving contact details for a precise follow-up. Keep answers short.`;

  const user = `Question: ${question}

Context:
${topContext.map((c, i) => `(${i+1}) ${cleanMarkdown(c.text)}`).join('\n\n')}`;

  const res = await fetch('https://api.openai.com/v1/chat/completions', {
    method: 'POST',
    headers: { 'Authorization': `Bearer ${OPENAI_API_KEY}`, 'Content-Type': 'application/json' },
    body: JSON.stringify({
      model: OPENAI_CHAT_MODEL,
      temperature: 0.2,
      messages: [
        { role: 'system', content: system },
        { role: 'user', content: user }
      ]
    })
  });
  if (!res.ok) throw new Error(`Chat failed: ${res.status} ${await res.text()}`);
  const json = await res.json();
  return json.choices?.[0]?.message?.content?.trim() || 'Sorry, no reply.';
}

// routes
app.get('/', (req, res) => res.sendFile(path.join(__dirname, 'index.html')));

app.post('/api/chat', async (req, res) => {
  try {
    const { message } = req.body || {};
    if (!message) return res.status(400).json({ error: 'Missing message' });
    if (!OPENAI_API_KEY) return res.status(400).json({ error: 'Missing OPENAI_API_KEY' });

    let top = [];
    if (INDEX.length) {
      const qEmb = await embedText(message);
      top = INDEX
        .map(item => ({ ...item, score: cosine(qEmb, item.embedding) }))
        .sort((a, b) => b.score - a.score)
        .slice(0, 4);
    }
    const answer = await chatWithContext(message, top);
    res.json({ answer, sources: top.map(t => ({ id: t.id, score: +t.score.toFixed(3) })) });
  } catch (e) {
    console.error(e);
    res.status(500).json({ error: 'Chat error' });
  }
});

app.post('/api/lead', (req, res) => {
  try {
    const { name, contact, context = '' } = req.body || {};
    if (!name || !contact) return res.status(400).json({ error: 'Missing name/contact' });
    if (!fs.existsSync(dataDir)) fs.mkdirSync(dataDir);
    const csvPath = path.join(dataDir, 'leads.csv');
    const line = `"${new Date().toISOString()}","${(name||'').replace(/"/g,'""')}","${(contact||'').replace(/"/g,'""')}","${(context||'').replace(/"/g,'""')}"\n`;
    fs.appendFileSync(csvPath, line);
    res.json({ ok: true });
  } catch (e) {
    console.error(e);
    res.status(500).json({ error: 'Lead error' });
  }
});

app.listen(Number(PORT), () => console.log(`Server running on http://localhost:${PORT}`));
