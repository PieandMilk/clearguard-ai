#!/usr/bin/env node
'use strict';

/**
 * ECC SessionStart Context Hook (adapted from affaan-m/ECC memory-persistence)
 * Injects a concise ClearGuard AI + ECC operating brief on session start.
 */

const output = {
  injectSteps: [
    {
      systemMessage: {
        systemMessage:
          'ECC Harness Active (clearguard-ai): Follow AGENTS.md, .agents/rules/{common,python,react,typescript,web}, and .agents/skills/. Enforce TDD (red-green-refactor), zero hardcoded secrets, parameterized SQL, strict Pydantic v2 contracts, and run the ECC verification-loop before declaring any phase complete.',
      },
    },
  ],
};

process.stdout.write(JSON.stringify(output) + '\n');
