// Export reviewed direct-GPT experiment answers using the official two-column template.
import fs from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { parseArgs } from 'node:util';
import { FileBlob, SpreadsheetFile } from '@oai/artifact-tool';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const outputDir = path.join(root, 'outputs', 'gpt-direct');
const combined = JSON.parse(await fs.readFile(path.join(outputDir, 'combined.json'), 'utf8'));
const { values: options, positionals } = parseArgs({
  options: { output: { type: 'string' } }, allowPositionals: true,
});
const allowedIssueIds = new Set(positionals);
const output = options.output ? path.resolve(options.output) : path.join(outputDir, 'submission-gpt-experimental.xlsx');
const { rows, validation } = combined;
if (rows.length !== 908 || validation.missing.length || new Set(rows.map(r => r[0])).size !== 908) {
  throw new Error('All 908 unique source IDs must be present before export.');
}
if (validation.issues.some(issue => !allowedIssueIds.has(issue.id))) {
  throw new Error('Unreviewed source or format issue; inspect validation.json before export.');
}
for (const [id, answer] of rows) {
  if (typeof id !== 'string' || typeof answer !== 'string' ||
      !answer.trim() || answer.length > 32767) {
    throw new Error(`Invalid or overlong answer at ID ${id}; export stopped.`);
  }
}
const workbook = await SpreadsheetFile.importXlsx(await FileBlob.load(
  path.join(root, '..', 'multimodal_table_recognition', 'submit-template.xlsx')));
const sheet = workbook.worksheets.getItemAt(0);
// The supplied template contains only its header; IDs come from tests.xlsx.
const header = sheet.getRange('A1:B1').values[0];
if (header[0] !== 'id' || header[1] !== 'answer') throw new Error('Unexpected template columns.');
sheet.getRange('A1:B1').values = [['id', 'answer']];
sheet.getRange('A2:B909').setNumberFormat('@');
sheet.getRange('A2:B909').values = rows.map(row => row.map(text => text.startsWith('=') ? "'" + text : text));
sheet.getRange('A1:A909').format.columnWidth = 10;
sheet.getRange('B1:B909').format.columnWidth = 120;
sheet.freezePanes.freezeRows(1);
workbook.recalculate();
await fs.mkdir(path.dirname(output), { recursive: true });
for (const [name, range] of [['preview', 'A17:B21'], ['preview-243', 'A242:B246'], ['preview-489', 'A488:B492'],
  ['preview-704', 'A704:B706'], ['preview-769', 'A770:B774'], ['preview-788', 'A788:B790'],
  ['preview-817', 'A817:B819'], ['preview-903-904', 'A903:B906']]) {
  const preview = await workbook.render({sheetName: sheet.name, range, scale: 1.5, format: 'png'});
  await fs.writeFile(path.join(path.dirname(output), `${name}.png`), new Uint8Array(await preview.arrayBuffer()));
}
await (await SpreadsheetFile.exportXlsx(workbook)).save(output);
console.log(JSON.stringify({output, rows: rows.length, reviewed_source_issue_ids: [...allowedIssueIds]}));
