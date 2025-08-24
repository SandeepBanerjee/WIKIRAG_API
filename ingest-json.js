import 'dotenv/config';
import fs from 'node:fs';
import path from 'node:path';
import { RecursiveCharacterTextSplitter } from 'langchain/text_splitter';
import { Document } from '@langchain/core/documents';
import { OpenAIEmbeddings } from '@langchain/openai';


const ORG = process.env.AZDO_ORG;         
const PROJECT = process.env.AZDO_PROJECT;
const WIKI_ENV = process.env.AZDO_WIKI;
const PAT = process.env.AZDO_PAT;

if (!ORG || !PROJECT || !PAT) {
  console.error('Missing AZDO_ORG / AZDO_PROJECT / AZDO_PAT'); process.exit(1);
}


const ORG_URL = ORG.startsWith('http') ? ORG : `https://dev.azure.com/${ORG}`;
const ORG_BASE = ORG_URL.replace(/\/$/, ''); 
const HEADERS = {
  'Accept': 'application/json',
  'Authorization': `Basic ${Buffer.from(':' + PAT).toString('base64')}`,
  'X-TFS-FedAuthRedirect': 'Suppress',
};
const APIv = '7.0';

async function j(url) {
  const r = await fetch(url, { headers: HEADERS });
  const text = await r.text();
  if (!r.ok) {
    throw new Error(`[${r.status}] ${r.statusText} -> ${url}\nBody: ${text}`);
  }
  try { return JSON.parse(text); } catch { return text; }
}

// 1) Discover wikis to get the right identifier (name or id)
async function getWikiIdentifier() {
  const listUrl = `${ORG_BASE}/${encodeURIComponent(PROJECT)}/_apis/wiki/wikis?api-version=${APIv}`;
  const data = await j(listUrl);
  if (!data?.value?.length) {
    throw new Error(`No wikis found in project ${PROJECT}. Create a page in the Project Wiki first.`);
  }

  // Prefer exact match by name (case-insensitive), otherwise accept an id match, else take first
  const byName = WIKI_ENV
    ? data.value.find(w => (w.name || '').toLowerCase() === WIKI_ENV.toLowerCase())
    : null;
  const byId = WIKI_ENV
    ? data.value.find(w => (w.id || '').toLowerCase() === WIKI_ENV.toLowerCase())
    : null;
  const chosen = byName || byId || data.value[0];

  console.log('[ingest] Wikis available:', data.value.map(w => `${w.name} (${w.type})`).join(', '));
  console.log('[ingest] Using wiki:', chosen.name, 'id:', chosen.id, 'type:', chosen.type);

  // Use ID (works for both Project and Code wikis)
  return chosen.id;
}

// 2) Build BASE once we have the id
async function buildBase() {
  const wikiId = await getWikiIdentifier();
  const BASE = `${ORG_BASE}/${encodeURIComponent(PROJECT)}` +
               `/_apis/wiki/wikis/${encodeURIComponent(wikiId)}/pages?api-version=${APIv}`;
  return BASE;
}

function flatten(node, list = []) {
  if (!node) return list;
  if (node.path && node.path !== '/') list.push(node.path);
  for (const c of (node.subPages || [])) flatten(c, list);
  return list;
}

async function main() {
  console.time('ingest-json');
  const BASE = await buildBase();

  // Get full tree from root
  const tree = await j(`${BASE}&path=${encodeURIComponent('/')}&recursionLevel=Full`);
  const paths = flatten(tree);
  console.log(`[ingest] Found ${paths.length} pages`);

  const splitter = new RecursiveCharacterTextSplitter({ chunkSize: 800, chunkOverlap: 120 });
  const docs = [];

  for (let i = 0; i < paths.length; i++) {
    const p = paths[i];
    try {
      const page = await j(`${BASE}&path=${encodeURIComponent(p)}&includeContent=true`);
      if (!page?.content) continue;
      const chunks = await splitter.splitText(page.content);
      chunks.forEach((chunk, idx) => {
        docs.push(new Document({
          pageContent: chunk,
          metadata: { path: page.path, remoteUrl: page.remoteUrl, chunk: idx }
        }));
      });
      if ((i + 1) % 10 === 0) console.log(`Processed ${i + 1}/${paths.length}`);
    } catch (e) {
      console.warn('Skip', p, e.message);
    }
  }

  // Embed & save JSON…
  const embedModel = 'text-embedding-3-small';
  const embedder = new OpenAIEmbeddings({ model: embedModel });
  const vectors = [], metadatas = [], texts = [];
  for (const d of docs) {
    const v = await embedder.embedQuery(d.pageContent);
    vectors.push(v);
    metadatas.push(d.metadata);
    texts.push(d.pageContent);
  }

  const out = { embeddingModel: embedModel, vectors, metadatas, texts };
  const OUT = path.join('data', 'memory_index.json');
  fs.mkdirSync(path.dirname(OUT), { recursive: true });
  fs.writeFileSync(OUT, JSON.stringify(out));
  console.timeEnd('ingest-json');
  console.log('Saved →', OUT);
}

main().catch(e => { console.error(e); process.exit(1); });

