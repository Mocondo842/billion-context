import test from "node:test";
import assert from "node:assert/strict";
import type http from "node:http";
import { createCore, defaultConfig, defaultPrompts, type Config, type PackSurface } from "acp-kernel";
import type { GoogleContent, GoogleRequestBody } from "acp-kernel/wire";
import { prepareGoogle } from "../src/server/prepare-google.ts";
import { createSession, type Session } from "../src/session.ts";
import { SessionStore, _setStoreForTest } from "../src/persist.ts";
import type { ProxyOptions } from "../src/config.ts";

const MODEL = "gemini-test";
const LIMIT = 1_000_000;

function buildConfig(): Config {
  const base = defaultConfig(LIMIT);
  return {
    ...base,
    preserveRecentMessages: 0,
    preserveRecentTokens: 0,
    compress: { ...base.compress, minCompressRange: 10 },
    nudge: { ...base.nudge, minPressureBenefitTokens: 100 },
  };
}

function buildOpts(config: Config): ProxyOptions {
  return {
    port: 0,
    host: "127.0.0.1",
    upstream: "https://generativelanguage.googleapis.com",
    routes: {},
    modelContextLimit: LIMIT,
    kernelConfig: config,
    compress: { injectTool: true, injectNudge: true },
    stableSystemAnchor: false,
    promptCache: { routing: "auto" },
    sessionHeader: "x-acp-session",
    log: false,
    debug: false,
    passthrough: false,
    autoUpdate: false,
    compat: { roles: {} },
    streamErrorShape: "protocol",
    passthroughSource: null,
    autoRestartOnUpdate: false,
    updateTag: "latest",
    advisoryCheck: false,
    releaseNotesCheck: false,
    mitm: { enabled: false, domains: [] },
  };
}

function history(lastTurn: GoogleContent): GoogleContent[] {
  return [
    { role: "user", parts: [{ text: "start" }] },
    { role: "model", parts: [{ text: "ok" }] },
    { role: "user", parts: [{ text: "context " + "x".repeat(80_000) }] },
    {
      role: "model",
      parts: [
        { text: "ready" },
        { functionCall: { name: "add", args: { a: 1, b: 2 }, id: "call_1" } },
      ],
    },
    lastTurn,
  ];
}

const TOOL_RESPONSE_TURN: GoogleContent = {
  role: "user",
  parts: [{ functionResponse: { name: "add", response: { result: 3 }, id: "call_1" } }],
};

const USER_TEXT_TURN: GoogleContent = {
  role: "user",
  parts: [{ text: "continue" }],
};

async function runPrepare(opts: {
  lastTurn: GoogleContent;
  usage: number;
}): Promise<{ session: Session; body: GoogleRequestBody; nudgeOutcome?: string; logs: string[] }> {
  _setStoreForTest(new SessionStore({ enabled: false }));
  const config = buildConfig();
  const session = createSession(`issue7251-${Math.random().toString(36).slice(2)}`);
  session.stats.lastInputTokens = opts.usage;
  session.stats.lastInputTokensSource = "usage";
  const logs: string[] = [];
  const parsed: GoogleRequestBody = {
    contents: history(opts.lastTurn),
    generationConfig: { maxOutputTokens: 4096 },
  };
  const prepared = await prepareGoogle(
    parsed,
    buildOpts(config),
    createCore(),
    config,
    defaultPrompts,
    {} as PackSurface,
    (_level, msg) => logs.push(msg),
    session,
    false,
    LIMIT,
    MODEL,
    false,
    false,
    "https://generativelanguage.googleapis.com",
    { headers: {} } as http.IncomingMessage,
  );
  return {
    session,
    body: prepared.parsedBody as GoogleRequestBody,
    nudgeOutcome: prepared.nudgeOutcome,
    logs,
  };
}

test("routine nudge is deferred when the trailing Google content carries a functionResponse", async () => {
  const { body, nudgeOutcome, logs } = await runPrepare({
    lastTurn: TOOL_RESPONSE_TURN,
    usage: 800_000,
  });
  assert.equal(nudgeOutcome, "skipped");
  assert.ok(
    logs.some((line) => line.includes("deferred on tool-response turn")),
    "deferral is logged",
  );
  const last = body.contents?.[body.contents.length - 1];
  assert.ok(last, "last content present");
  assert.deepEqual(last.parts, TOOL_RESPONSE_TURN.parts, "no nudge text was injected");
});

test("emergency nudge still injects on a functionResponse turn", async () => {
  const { body, nudgeOutcome } = await runPrepare({
    lastTurn: TOOL_RESPONSE_TURN,
    usage: 980_000,
  });
  assert.equal(nudgeOutcome, "injected");
  const last = body.contents?.[body.contents.length - 1];
  assert.ok(last, "last content present");
  assert.ok(
    (last.parts ?? []).some((p) => p.functionResponse !== undefined),
    "functionResponse stays on the wire",
  );
  assert.ok(
    (last.parts ?? []).some((p) => typeof p.text === "string" && p.text.length > 0),
    "emergency nudge text was injected",
  );
});

test("routine nudge still injects on a plain user text turn", async () => {
  const { body, nudgeOutcome } = await runPrepare({
    lastTurn: USER_TEXT_TURN,
    usage: 800_000,
  });
  assert.equal(nudgeOutcome, "injected");
  const last = body.contents?.[body.contents.length - 1];
  assert.ok(last, "last content present");
  assert.ok(
    (last.parts ?? []).some((p) => typeof p.text === "string" && p.text.length > "continue".length),
    "nudge text accompanies the user turn",
  );
});
