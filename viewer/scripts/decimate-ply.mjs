#!/usr/bin/env node
// Stream ASCII XYZ PLY into a bounded sample without loading source or output into memory.
import { createReadStream, createWriteStream } from 'node:fs';
import { createInterface } from 'node:readline';

const [input, output, requested] = process.argv.slice(2);
const limit = requested === undefined ? 500_000 : Number(requested);
if (!input || !output || !Number.isSafeInteger(limit) || limit < 1) {
  console.error('Usage: node scripts/decimate-ply.mjs INPUT.ply OUTPUT.ply [max-points]'); process.exit(2);
}
const reader = createInterface({ input: createReadStream(input), crlfDelay: Infinity });
const writer = createWriteStream(output);
let header = true, vertexCount = -1, seen = 0, emitted = 0, stride = 1, headerLines = [], ended = false;
for await (const line of reader) {
  if (header) {
    headerLines.push(line);
    if (line.startsWith('element vertex ')) vertexCount = Number(line.split(/\s+/)[2]);
    if (line === 'end_header') {
      header = false;
      if (!Number.isSafeInteger(vertexCount) || vertexCount < 1) throw Error('Invalid PLY vertex count');
      if (!headerLines.some(x => x === 'format ascii 1.0')) throw Error('Only ASCII PLY is supported');
      const props = headerLines.filter(x => x.startsWith('property ')).map(x => x.split(/\s+/).at(-1));
      if (!['x','y','z'].every(x => props.includes(x))) throw Error('PLY must contain XYZ properties');
      stride = Math.max(1, Math.ceil(vertexCount / limit));
      const targetCount = Math.ceil(vertexCount / stride);
      writer.write(headerLines.map(x => x.startsWith('element vertex ') ? `element vertex ${targetCount}` : x).join('\n') + '\n');
    }
    continue;
  }
  if (seen >= vertexCount) { if (line.trim()) { /* Ignore trailing elements; target format contains vertex records only. */ } continue; }
  const values = line.trim().split(/\s+/);
  if (values.length < 3 || values.slice(0,3).some(v => !Number.isFinite(Number(v)))) throw Error(`Invalid XYZ vertex at row ${seen + 1}`);
  if (seen % stride === 0) { writer.write(line + '\n'); emitted++; }
  seen++;
}
if (header || seen !== vertexCount) throw Error(`Expected ${vertexCount} vertices; read ${seen}`);
await new Promise((resolve, reject) => writer.end(resolve).on('error', reject));
console.log(`Wrote ${emitted}/${vertexCount} vertices (stride ${stride}) to ${output}`);
