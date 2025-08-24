// ingest.js
// Fetch Azure DevOps Wiki pages → chunk → embed → persist HNSW index to ./data/hnsw
// Run: npm run ingest

import 'dotenv/config';
import fs from 'node:fs';
import path from 'node:path';
import { RecursiveCharacterTextSplitter } from 'langchain/text_splitter';
import { Document } from '@langchain/core/documents';
import { OpenAIEmbeddings } from '@langchain/openai';
import { HNSWLib } from '@langchain/community/vectorstores/hnswlib';

const ORG = process.env.AZDO_ORG;          // e.g., https://dev.azure.com/myorg
const PROJECT = process.env.AZDO_PROJECT;  // e.g., MyProject
const WIKI = process.env.AZDO_WIKI;        // e.g., MyWiki
const PAT = process.env.AZDO_PAT;          // PAT with Wiki Read scope
const INDEX_DIR = process.env.INDEX_DIR || path.join('data', 'hnsw');

if (!ORG || !PROJECT || !WIKI || !PAT) {
  console.error('\n[ingest] Missing one or more env vars: AZDO_ORG, AZDO_PROJECT, AZDO_WIKI, AZDO_PAT');
  process.exit(1);
}

const BASE = `${ORG.replace(/\/$/, '')}/${encodeURIComponent(PROJECT)}/_apis/wiki/wikis/${encodeURIComponent(WIKI)}/pages?api-version=7.1`;

const authHeader = () => {
  // Basic <base64(username:pat)> — username can be empty
  const b64 = Buffer.from(`:${PAT}`).toString('base64');
  return `Basic ${b64}`;
};

async function fetchJSON(url) {
  const res = await fetch(url, {
    headers: {
      'Accept': 'application/json',
      'Authorization': authHeader(),
      'X-TFS-FedAuthRedirect': 'Suppress',
    },
  });
  if (!res.ok) throw new Error(`[${res.status}] ${res.statusText} for ${url}`);
  return res.json();
}

function flattenPaths(node, list = []) {
  if (!node) return list;
  if (node.path && node.path !== '/') list.push(node.path);
  const kids = node.subPages || [];
  for (const child of kids) flattenPaths(child, list);
  return list;
}

async function pullTree() {
  const url = `${BASE}&path=/&recursionLevel=full`;
  const json = await fetchJSON(url);
  return flattenPaths(json);
}

async function pullPage(pathStr) {
  const url = `${BASE}&path=${encodeURIComponent(pathStr)}&includeContent=true`;
  const json = await fetchJSON(url);
  // Some pages may be empty or non-conformant
  if (!json?.content || typeof json.content !== 'string') return null;
  return {
    content: json.content,
    path: json.path,
    remoteUrl: json.remoteUrl,
  };
}

async function main() {
  console.time('[ingest] total');
  console.log('[ingest] Listing wiki tree...');
  const paths = await pullTree();
  console.log(`[ingest] Found ${paths.length} pages`);

  // Pull all pages with a simple concurrency limiter
  const docs = [];
  const splitter = new RecursiveCharacterTextSplitter({ chunkSize: 800, chunkOverlap: 120 });

  const CONCURRENCY = 8;
  let idx = 0;
  async function worker() {
    while (idx < paths.length) {
      const myIndex = idx++;
      const pth = paths[myIndex];
      try {
        const page = await pullPage(pth);
        if (!page) continue;
        const chunks = await splitter.splitText(page.content);
        chunks.forEach((chunk, i) => {
          docs.push(
            new Document({
              pageContent: chunk,
              metadata: { path: page.path, source: page.path, remoteUrl: page.remoteUrl, chunk: i },
            })
          );
        });
        if (myIndex % 10 === 0) console.log(`[ingest] Processed ${myIndex + 1}/${paths.length}`);
      } catch (e) {
        console.warn(`[ingest] Skip ${pth}: ${e.message}`);
      }
    }
  }

  await Promise.all(Array.from({ length: CONCURRENCY }, () => worker()));
  console.log(`[ingest] Total chunks: ${docs.length}`);

  // Build & save vector index
  if (!fs.existsSync(INDEX_DIR)) fs.mkdirSync(INDEX_DIR, { recursive: true });

  const embeddings = new OpenAIEmbeddings({ model: 'text-embedding-3-small' });
  const store = await HNSWLib.fromDocuments(docs, embeddings);

  console.log(`[ingest] Saving index → ${INDEX_DIR}`);
  await store.save(INDEX_DIR);

  console.timeEnd('[ingest] total');
}

main().catch((e) => {
  console.error('[ingest] Fatal:', e);
  process.exit(1);
});

/*
Add to .env (example):
AZDO_ORG=https://dev.azure.com/<org>
AZDO_PROJECT=<project>
AZDO_WIKI=<wiki name or id>
AZDO_PAT=<personal access token with Wiki Read>
INDEX_DIR=./data/hnsw
*/


// --- index.js CHANGES (load saved index if present) ---
// Add these imports at the top:
// import fs from 'node:fs';
// import path from 'node:path';
// import { HNSWLib } from '@langchain/community/vectorstores/hnswlib';

// Replace the vector store init block with:
/*
const INDEX_DIR = process.env.INDEX_DIR || path.join('data', 'hnsw');
let retriever;

if (fs.existsSync(INDEX_DIR)) {
  console.log(`[server] Loading HNSW index from ${INDEX_DIR} ...`);
  const embeddings = new OpenAIEmbeddings({ model: 'text-embedding-3-small' });
  const hnsw = await HNSWLib.load(INDEX_DIR, embeddings);
  retriever = hnsw.asRetriever(4);
} else {
  console.log('[server] No saved index found; using dummy docs (Phase 1).');
  const splitter = new RecursiveCharacterTextSplitter({ chunkSize: 700, chunkOverlap: 100 });
  const docs = [];
  for (const d of rawDocs) {
    const chunks = await splitter.splitText(d.content);
    chunks.forEach((chunk, i) => {
      docs.push(new Document({ pageContent: chunk, metadata: { source: d.page, path: d.path, chunk: i } }));
    });
  }
  const embeddings = new OpenAIEmbeddings({ model: 'text-embedding-3-small' });
  const vectorStore = await MemoryVectorStore.fromDocuments(docs, embeddings);
  retriever = vectorStore.asRetriever(4);
}
*/

/*
--- package.json additions ---
"dependencies": {
  "@langchain/community": "^0.2.0",
  "hnswlib-node": "^2.2.0"
}
,
"scripts": {
  "ingest": "node ingest.js"
}

--- .gitignore ---
.env
/data
*/
