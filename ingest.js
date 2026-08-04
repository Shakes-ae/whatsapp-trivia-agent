// Builds the vector store:
//   knowledge/*.md|txt  -> "facts" table   (one chunk per paragraph)
//   corrections.json    -> "corrections" table (semantic index of learned answers)
//
//   node ingest.js
//
// Re-run whenever knowledge files change. Requires VOYAGE_API_KEY in .env.
require("dotenv").config();
const fs = require("fs");
const path = require("path");
const lancedb = require("@lancedb/lancedb");
const { embed, embeddingsEnabled, VOYAGE_MODEL } = require("./embeddings");

if (!embeddingsEnabled()) {
  console.error("VOYAGE_API_KEY not set in .env — get a free key at https://dash.voyageai.com");
  process.exit(1);
}

function chunkFile(filePath) {
  const raw = fs.readFileSync(filePath, "utf8");
  const source = path.basename(filePath);
  return raw
    .split(/\r?\n\s*\r?\n/)
    .map((p) => p.replace(/<!--[\s\S]*?-->/g, "").trim())
    .filter((p) => p && !p.startsWith("#"))
    .map((text) => ({ text, source }));
}

function normKey(s) {
  return s.toLowerCase().replace(/[^a-z0-9 ]+/g, " ").replace(/\s+/g, " ").trim();
}

async function embedAll(texts) {
  const vectors = [];
  for (let i = 0; i < texts.length; i += 64) {
    vectors.push(...(await embed(texts.slice(i, i + 64), "document", 30_000)));
  }
  return vectors;
}

async function main() {
  const db = await lancedb.connect("./lancedb");

  const dir = "./knowledge";
  const files = fs.existsSync(dir)
    ? fs.readdirSync(dir).filter((f) => /\.(md|txt)$/i.test(f))
    : [];
  const chunks = files.flatMap((f) => chunkFile(path.join(dir, f)));
  if (chunks.length) {
    console.log(`Embedding ${chunks.length} fact chunks from ${files.length} files (${VOYAGE_MODEL})...`);
    const vectors = await embedAll(chunks.map((c) => c.text));
    const rows = chunks.map((c, i) => ({ vector: vectors[i], text: c.text, source: c.source }));
    await db.createTable("facts", rows, { mode: "overwrite" });
    console.log(`facts table rebuilt: ${rows.length} chunks`);
  } else {
    console.log("No knowledge files found — facts table not built.");
  }

  let corrections = [];
  try {
    corrections = JSON.parse(fs.readFileSync("corrections.json", "utf8"));
  } catch {}
  if (corrections.length) {
    console.log(`Embedding ${corrections.length} corrections...`);
    const vectors = await embedAll(corrections.map((c) => c.question));
    const rows = corrections.map((c, i) => ({
      vector: vectors[i],
      question: c.question,
      answer: c.answer,
      key: normKey(c.question),
    }));
    await db.createTable("corrections", rows, { mode: "overwrite" });
    console.log(`corrections index rebuilt: ${rows.length} entries`);
  } else {
    console.log("No corrections yet — corrections index not built.");
  }
}

main().catch((err) => {
  console.error(err.message);
  process.exit(1);
});
