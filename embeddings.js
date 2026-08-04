// Voyage AI embeddings client (Anthropic's recommended embeddings provider).
// Docs: https://docs.voyageai.com — get a key at https://dash.voyageai.com
const VOYAGE_API_KEY = process.env.VOYAGE_API_KEY;
const VOYAGE_MODEL = process.env.VOYAGE_MODEL || "voyage-3.5-lite";

function embeddingsEnabled() {
  return Boolean(VOYAGE_API_KEY);
}

/**
 * Embed a batch of texts.
 * @param {string[]} texts
 * @param {"query"|"document"} inputType - "document" when indexing, "query" when searching
 * @param {number} timeoutMs
 * @returns {Promise<number[][]>}
 */
async function embed(texts, inputType, timeoutMs = 10_000) {
  if (!VOYAGE_API_KEY) throw new Error("VOYAGE_API_KEY not set");
  const res = await fetch("https://api.voyageai.com/v1/embeddings", {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Authorization: `Bearer ${VOYAGE_API_KEY}`,
    },
    body: JSON.stringify({ input: texts, model: VOYAGE_MODEL, input_type: inputType }),
    signal: AbortSignal.timeout(timeoutMs),
  });
  if (!res.ok) {
    const body = await res.text().catch(() => "");
    throw new Error(`Voyage API ${res.status}: ${body.slice(0, 200)}`);
  }
  const json = await res.json();
  // Order is preserved, but sort by index to be safe
  return json.data.sort((a, b) => a.index - b.index).map((d) => d.embedding);
}

module.exports = { embed, embeddingsEnabled, VOYAGE_MODEL };
