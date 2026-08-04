// Retrieval layer: LanceDB vector store + Voyage embeddings.
// Feature-flagged on VOYAGE_API_KEY — everything degrades gracefully without it.
const lancedb = require("@lancedb/lancedb");
const { embed, embeddingsEnabled } = require("./embeddings");

const DB_PATH = "./lancedb";
let dbPromise = null;

function ragEnabled() {
  return embeddingsEnabled();
}

async function getDb() {
  if (!dbPromise) dbPromise = lancedb.connect(DB_PATH);
  return dbPromise;
}

async function openTableSafe(name) {
  try {
    const db = await getDb();
    const names = await db.tableNames();
    if (!names.includes(name)) return null;
    return await db.openTable(name);
  } catch {
    return null;
  }
}

function normKey(s) {
  return s.toLowerCase().replace(/[^a-z0-9 ]+/g, " ").replace(/\s+/g, " ").trim();
}

/**
 * Build a context block for the system prompt: relevant verified facts plus
 * corrections for semantically similar past questions. Returns "" on any
 * failure — retrieval must never block or break answering.
 */
async function retrieveContext(question) {
  if (!ragEnabled() || !question) return "";
  try {
    const [qVec] = await embed([question], "query", 2000);
    const parts = [];

    const facts = await openTableSafe("facts");
    if (facts) {
      const rows = await facts.vectorSearch(qVec).distanceType("cosine").limit(4).toArray();
      const good = rows.filter((r) => r._distance < 0.6); // cosine distance = 1 - similarity
      if (good.length) {
        parts.push(
          "Verified facts that may be relevant — trust these over your training data:\n" +
            good.map((r) => `- ${r.text}`).join("\n"),
        );
      }
    }

    const corrections = await openTableSafe("corrections");
    if (corrections) {
      const rows = await corrections.vectorSearch(qVec).distanceType("cosine").limit(3).toArray();
      const good = rows.filter((r) => r._distance < 0.45);
      if (good.length) {
        parts.push(
          "Corrected answers to similar past questions — use these:\n" +
            good.map((r) => `Q: ${r.question}\nA: ${r.answer}`).join("\n"),
        );
      }
    }

    return parts.length ? "\n\n" + parts.join("\n\n") : "";
  } catch (err) {
    console.warn("RAG retrieval skipped:", err.message);
    return "";
  }
}

/**
 * Best-effort upsert of one correction into the semantic index.
 * corrections.json remains the source of truth; `node ingest.js` rebuilds.
 */
async function indexCorrection(question, answer) {
  if (!ragEnabled()) return;
  try {
    const key = normKey(question);
    const [vec] = await embed([question], "document", 5000);
    const db = await getDb();
    const names = await db.tableNames();
    const row = { vector: vec, question, answer, key };
    if (!names.includes("corrections")) {
      await db.createTable("corrections", [row]);
    } else {
      const table = await db.openTable("corrections");
      await table.delete(`key = '${key.replace(/'/g, "''")}'`);
      await table.add([row]);
    }
  } catch (err) {
    console.warn("Correction indexing skipped:", err.message);
  }
}

module.exports = { ragEnabled, retrieveContext, indexCorrection };
