import 'dotenv/config';
import express from 'express';
import cors from 'cors';

import fs from 'node:fs';
import path from 'node:path';

import { ChatOpenAI, OpenAIEmbeddings } from '@langchain/openai';
import { RecursiveCharacterTextSplitter } from 'langchain/text_splitter';
import { MemoryVectorStore } from 'langchain/vectorstores/memory';
import { Document } from '@langchain/core/documents';
import { PromptTemplate } from '@langchain/core/prompts';



const PORT = process.env.PORT || 3001;
const MODEL = process.env.MODEL || 'gpt-4o-mini'; 

if (!process.env.OPENAI_API_KEY) {
  console.error('\nMissing OPENAI_API_KEY in environment. Add it to your .env file.');
  process.exit(1);
}

const rawDocs = [
  {
    page: 'Installing Node',
    path: '/setup/install-node',
    content:
      'To install Node.js, go to https://nodejs.org and download LTS. On Windows use the installer; on macOS use the pkg or Homebrew (brew install node). Verify with node -v and npm -v. If multiple versions are needed, use nvm.'
  },
  {
    page: 'Azure DevOps Pipeline Basics',
    path: '/devops/pipelines/basics',
    content:
      'Create an azure-pipelines.yml at repo root. Define trigger, pool, variables, and stages (build, test, deploy). Use predefined variables and secure secrets via variable groups or key vault.'
  },
  {
    page: 'Playwright E2E Setup',
    path: '/testing/playwright/setup',
    content:
      'Install with npm i -D @playwright/test. Initialize via npx playwright install. Create tests in tests/*.spec.ts and run npx playwright test. Use trace viewer for debugging failures.'
  }
];


const splitter = new RecursiveCharacterTextSplitter({ chunkSize: 700, chunkOverlap: 100 });
const docs = [];
for (const d of rawDocs) {
  const chunks = await splitter.splitText(d.content);
  chunks.forEach((chunk, i) => {
    docs.push(
      new Document({
        pageContent: chunk,
        metadata: { source: d.page, path: d.path, chunk: i }
      })
    );
  });
}

const embeddings = new OpenAIEmbeddings({ model: 'text-embedding-3-small' }); // cheap & good
const MEM_JSON = path.join('data','memory_index.json');
let retriever;

if (fs.existsSync(MEM_JSON)) {
  const { embeddingModel, vectors, metadatas, texts } = JSON.parse(fs.readFileSync(MEM_JSON,'utf8'));
  const embeddings = new OpenAIEmbeddings({ model: embeddingModel || 'text-embedding-3-small' });
  const store = new MemoryVectorStore(embeddings);
  const docs = texts.map((t,i)=> new Document({ pageContent: t, metadata: metadatas[i] }));
  await store.addVectors(vectors, docs);
  retriever = store.asRetriever(4);
  console.log('[server] Loaded JSON index:', MEM_JSON);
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


const llm = new ChatOpenAI({ model: MODEL, temperature: 0 });

const systemPrompt = `You are a precise internal assistant. Answer ONLY using the provided context. If the answer is not in the context, say "I don't know based on our docs." Keep answers concise (4-8 sentences) and include any commands or file paths in inline code.
`;

const answerTemplate = new PromptTemplate({
  template: `${systemPrompt}\n\nContext:\n{context}\n\nQuestion: {question}\n\nHelpful, grounded answer:`,
  inputVariables: ['context', 'question']
});

// ---- Server ----
const app = express();
app.use(cors());
app.use(express.json());

app.get('/health', (req, res) => res.json({ ok: true }));

app.post('/chat', async (req, res) => {
  try {
    const { question } = req.body || {};
    if (!question || typeof question !== 'string') {
      return res.status(400).json({ error: 'Missing "question" in JSON body.' });
    }

    const retrieved = await retriever.getRelevantDocuments(question);

    const unique = new Map();
    const contextParts = retrieved.map((doc, idx) => {
      const srcKey = `${doc.metadata.source}|${doc.metadata.path}`;
      if (!unique.has(srcKey)) {
        unique.set(srcKey, { page: doc.metadata.source, path: doc.metadata.path });
      }
      return `[#${idx + 1}] Source: ${doc.metadata.source} (${doc.metadata.path})\n${doc.pageContent}`;
    });

    const context = contextParts.join('\n\n---\n\n');

    const prompt = await answerTemplate.format({ context, question });
    const completion = await llm.invoke([{ role: 'user', content: prompt }]);

    const sources = Array.from(unique.values());

    return res.json({ answer: completion.content, sources });
  } catch (err) {
    console.error('Chat error:', err);
    return res.status(500).json({ error: 'RAG failed. Check server logs.' });
  }
});

app.listen(PORT, () => {
  console.log(`\nRAG backend running on http://localhost:${PORT}`);
});