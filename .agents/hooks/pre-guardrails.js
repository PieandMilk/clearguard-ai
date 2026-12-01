#!/usr/bin/env node
'use strict';

/**
 * ECC Fail-Closed PreToolUse Guardrail Hook (hardened per ECC security-reviewer)
 * - Fails CLOSED on invalid payloads, oversized stdin, or runtime exceptions.
 * - Blocks hardcoded secrets across file writes AND shell commands.
 * - Covers modern OpenAI (sk-proj-/sk-svcacct-), Anthropic (sk-ant-), Gemini (AIza),
 *   Groq (gsk_), GitHub (ghp_/github_pat_), AWS (AKIA), private keys, and DB URIs.
 * - Blocks destructive git flags (--no-verify, -n, --force/-f on main/master) and root rm.
 * - Prompts before modifying any .env* file (except .env.example).
 */

const path = require('path');

const MAX_STDIN_BYTES = 2 * 1024 * 1024; // 2 MiB cap

const SECRET_PATTERNS = [
  /sk-(?:proj-|svcacct-|ant-)?[A-Za-z0-9_-]{20,}/,
  /AIza[0-9A-Za-z_-]{30,}/,
  /gsk_[A-Za-z0-9]{20,}/,
  /ghp_[A-Za-z0-9]{30,}/,
  /github_pat_[A-Za-z0-9_]{20,}/,
  /AKIA[0-9A-Z]{16}/,
  /-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----/,
  /postgres(?:ql)?:\/\/[^:\s/]+:[^@\s$]{8,}@/i,
];

const DANGEROUS_CMD_PATTERNS = [
  /git\s+commit\b.*(?:--no-verify|\s-n(?:\s|$))/,
  /git\s+push\b.*--no-verify/,
  /git\s+push\b.*(?:--force(?:-with-lease)?|\s-f(?:\s|$)).*\b(?:main|master)\b/,
  /git\s+push\b.*\b(?:main|master)\b.*(?:--force(?:-with-lease)?|\s-f(?:\s|$))/,
  /rm\s+-[a-z]*r[a-z]*f[a-z]*\s+\/(?:\*|\s|$)/,
  /rm\s+-[a-z]*f[a-z]*r[a-z]*\s+\/(?:\*|\s|$)/,
];

const WRITE_TOOLS = new Set([
  'write_file',
  'edit_file',
  'write_to_file',
  'replace_file_content',
  'multi_replace_file_content',
  'MultiEdit',
]);

let settled = false;
function respond(decision, reason) {
  if (settled) return;
  settled = true;
  const payload = reason ? { decision, reason } : { decision };
  process.stdout.write(JSON.stringify(payload) + '\n');
}

const chunks = [];
let totalBytes = 0;

process.stdin.on('data', (chunk) => {
  totalBytes += chunk.length;
  if (totalBytes > MAX_STDIN_BYTES) {
    process.stdin.destroy();
    respond('deny', 'ECC Guardrail denied oversized hook payload (>2 MiB).');
    return;
  }
  chunks.push(chunk);
});

process.stdin.on('error', () => {
  respond('deny', 'ECC Guardrail failed closed on stdin read error.');
});

process.stdin.on('end', () => {
  if (settled) return;
  try {
    const raw = Buffer.concat(chunks).toString('utf8').trim();
    if (!raw) {
      respond('deny', 'ECC Guardrail failed closed on empty hook payload.');
      return;
    }
    const input = JSON.parse(raw);
    if (!input || typeof input !== 'object' || Array.isArray(input)) {
      respond('deny', 'ECC Guardrail failed closed on malformed hook payload.');
      return;
    }

    const toolCall = input.toolCall || {};
    const name = String(toolCall.name || '');
    const args = toolCall.args || {};

    if (name === 'run_command') {
      const cmd = String(args.CommandLine || args.command || '');
      for (const pattern of DANGEROUS_CMD_PATTERNS) {
        if (pattern.test(cmd)) {
          respond('deny', `ECC Guardrail blocked unsafe command matching ${pattern}`);
          return;
        }
      }
      for (const pattern of SECRET_PATTERNS) {
        if (pattern.test(cmd)) {
          respond('deny', `ECC Secret Protection blocked secret in command matching ${pattern}`);
          return;
        }
      }
    }

    if (WRITE_TOOLS.has(name)) {
      const targetPath = String(
        args.Path || args.path || args.TargetFile || args.targetFile || args.filePath || ''
      );
      const base = path.basename(targetPath);
      if (/^\.env(\..+)?$/i.test(base) && base.toLowerCase() !== '.env.example') {
        respond('ask', `ECC Config Protection: modifying sensitive env file (${base}) requires approval.`);
        return;
      }

      const contentParts = [
        args.Content,
        args.content,
        args.CodeContent,
        args.Replacement,
        args.ReplacementContent,
      ]
        .filter((v) => typeof v === 'string')
        .join('\n');

      for (const pattern of SECRET_PATTERNS) {
        if (pattern.test(contentParts)) {
          respond('deny', `ECC Secret Protection blocked hardcoded secret matching ${pattern}`);
          return;
        }
      }
    }

    respond('allow');
  } catch (_err) {
    respond('deny', 'ECC Guardrail failed closed while parsing hook payload.');
  }
});
