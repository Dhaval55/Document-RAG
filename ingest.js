import "dotenv/config";
import fs from "node:fs";
import { GoogleGenAI } from "@google/genai";

const ai = new GoogleGenAI({
    apiKey: process.env.GEMINI_API_KEY
});

// 1. Read document
const document = fs.readFileSync(
    "./documents/hr-policy.txt",
    "utf8"
);

// 2. Divide document into chunks
const chunks = document
    .split(/\n\n(?=[A-Z ]+POLICY)/)
    .map(chunk => chunk.trim())
    .filter(Boolean);

const vectorStore = [];
console.log("chunks",chunks)
// 3. Generate embedding for each chunk
for (const chunk of chunks) {

    const response = await ai.models.embedContent({
        model: "gemini-embedding-001",
        contents: chunk,
        config: {
            taskType: "RETRIEVAL_DOCUMENT"
        }
    });

    const embedding = response.embeddings[0].values;

    vectorStore.push({
        text: chunk,
        embedding: embedding
    });

    console.log("Indexed:", chunk.split("\n")[0]);
}

// 4. Store text and embeddings
fs.writeFileSync(
    "vector-store.json",
    JSON.stringify(vectorStore, null, 2)
);

console.log("Document indexing completed");