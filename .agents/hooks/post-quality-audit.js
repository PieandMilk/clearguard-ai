#!/usr/bin/env node
'use strict';

/**
 * ECC PostToolUse Observation & Hygiene Hook (adapted from affaan-m/ECC observe & check-console-log)
 * Records lightweight tool execution telemetry into .agents/logs/ecc-observations.jsonl.
 */

const fs = require('fs');
const path = require('path');

let raw = '';
process.stdin.setEncoding('utf8');
process.stdin.on('data', (chunk) => {
  raw += chunk;
});
process.stdin.on('end', () => {
  try {
    const input = raw.trim() ? JSON.parse(raw) : {};
    const toolCall = input.toolCall || {};
    const args = toolCall.args || {};
    const logDir = path.resolve(__dirname, '..', 'logs');
    fs.mkdirSync(logDir, { recursive: true });

    const entry = {
      ts: new Date().toISOString(),
      tool: toolCall.name || 'unknown',
      target: args.Path || args.CommandLine || '',
      error: input.error || null,
    };

    fs.appendFileSync(path.join(logDir, 'ecc-observations.jsonl'), JSON.stringify(entry) + '\n', 'utf8');
  } catch (_err) {
    // Non-blocking observer
  }
  process.stdout.write('{}\n');
});
