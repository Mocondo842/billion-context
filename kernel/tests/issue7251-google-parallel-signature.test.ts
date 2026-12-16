import test from "node:test";
import assert from "node:assert/strict";
import { buildIntegrityPre, computeIntegrityWithdrawals } from "../src/turn-integrity.js";
import { prune } from "../src/prune.js";
import { createInitialState } from "../src/state.js";
import { coreToGoogle } from "../src/wire/google.js";
import type { CompressionBlock, CompressionState, CoreMessage } from "../src/types.js";
import type { BiliMessage } from "../src/wire/bili-message.js";

type SignedCore = CoreMessage & {
  googleThoughtSignature?: string;
  rawGoogleParts?: unknown[];
  wireIndex?: number;
};

function user(id: string, text = "u"): CoreMessage {
  return { id, role: "user", contentType: "text", text };
}

function call(id: string, toolCallId: string, signature?: string): SignedCore {
  const part: Record<string, unknown> = {
    functionCall: { name: "read", args: { id: toolCallId }, id: toolCallId },
  };
  if (signature !== undefined) part.thoughtSignature = signature;
  return {
    id,
    role: "assistant",
    contentType: "tool-call",
    toolName: "read",
    toolCallId,
    text: JSON.stringify({ id: toolCallId }),
    rawGoogleParts: [part],
    ...(signature !== undefined ? { googleThoughtSignature: signature } : {}),
  };
}

function result(id: string, toolCallId: string): CoreMessage {
  return {
    id,
    role: "tool",
    contentType: "tool-result",
    toolName: "read",
    toolCallId,
    text: "ok",
    rawGoogleParts: [
      { functionResponse: { name: "read", id: toolCallId, response: { output: "ok" } } },
    ],
  } as CoreMessage;
}

function parallelTurn(first: SignedCore, second: SignedCore): CoreMessage[] {
  return [
    user("m0"),
    first,
    second,
    result("m3", "call_1"),
    result("m4", "call_2"),
    user("m5"),
  ];
}

function blockCovering(id: string, covered: string[]): CompressionBlock {
  return {
    blockId: id,
    runId: "run-1",
    tier: 1,
    summary: "recap",
    directMessageIds: covered,
    effectiveMessageIds: covered,
    directBlockIds: [],
    compressedTokens: 100,
    createdAt: 1,
    survivedCount: 0,
    generation: "young",
    active: true,
  };
}

function stateWithBlock(id: string, covered: string[]): CompressionState {
  const state = createInitialState();
  state.blocks.push(blockCovering(id, covered));
  return state;
}

test("INV3 withdraws the whole turn when a signed Gemini call folds while an unsigned sibling stays", () => {
  const messages = parallelTurn(call("m1", "call_1", "sig-real"), call("m2", "call_2"));
  assert.deepEqual(buildIntegrityPre(messages).signedCallIds, new Set(["m1"]));

  const out = computeIntegrityWithdrawals(messages, new Set(["m1"]));
  assert.deepEqual(out.withdrawn, new Set(["m1", "m2", "m3", "m4"]));
  assert.equal(out.splitTurnCount, 1);
  assert.equal(out.splitPairCount, 0);
});

test("INV3 recognizes a signature carried only by rawGoogleParts", () => {
  const rawSigned: SignedCore = {
    id: "m1",
    role: "assistant",
    contentType: "tool-call",
    toolName: "read",
    toolCallId: "call_1",
    text: JSON.stringify({ id: "call_1" }),
    rawGoogleParts: [
      {
        functionCall: { name: "read", args: { id: "call_1" }, id: "call_1" },
        thoughtSignature: "sig-raw",
      },
    ],
  };
  const messages = parallelTurn(rawSigned, call("m2", "call_2"));
  assert.deepEqual(buildIntegrityPre(messages).signedCallIds, new Set(["m1"]));

  const out = computeIntegrityWithdrawals(messages, new Set(["m1"]));
  assert.deepEqual(out.withdrawn, new Set(["m1", "m2", "m3", "m4"]));
  assert.equal(out.splitTurnCount, 1);
});

test("INV3 leaves fully folded, fully visible, and unsigned ordinary calls alone", () => {
  const signedFirst = call("m1", "call_1", "sig-real");
  const unsignedSecond = call("m2", "call_2");
  const messages = parallelTurn(signedFirst, unsignedSecond);

  assert.equal(
    computeIntegrityWithdrawals(messages, new Set(["m1", "m2", "m3", "m4"])).withdrawn.size,
    0,
  );
  assert.equal(computeIntegrityWithdrawals(messages, new Set()).withdrawn.size, 0);

  const unsignedMessages = parallelTurn(call("m1", "call_1"), call("m2", "call_2"));
  assert.equal(
    computeIntegrityWithdrawals(
      unsignedMessages,
      new Set(["m1", "m2", "m3", "m4"]),
    ).withdrawn.size,
    0,
  );
  const splitPair = computeIntegrityWithdrawals(unsignedMessages, new Set(["m1"]));
  assert.equal(splitPair.splitTurnCount, 0);
  assert.equal(splitPair.splitPairCount, 1);
  assert.deepEqual(splitPair.withdrawn, new Set(["m1", "m3"]));
});

test("INV3 does not fire when the signed call stays visible and the unsigned sibling folds", () => {
  const messages = parallelTurn(call("m1", "call_1", "sig-real"), call("m2", "call_2"));
  const out = computeIntegrityWithdrawals(messages, new Set(["m2", "m4"]));
  assert.equal(out.withdrawn.size, 0);
  assert.equal(out.splitTurnCount, 0);
});

test("prune heals a persisted split turn without mutating the original call or raw part", () => {
  const signedPart = {
    functionCall: { name: "read", args: { path: "a" }, id: "call_1" },
    thoughtSignature: "sig-real",
  };
  const unsignedPart = {
    functionCall: { name: "read", args: { path: "b" }, id: "call_2" },
  };
  const signed: SignedCore = {
    id: "m1",
    role: "assistant",
    contentType: "tool-call",
    toolName: "read",
    toolCallId: "call_1",
    text: JSON.stringify({ path: "a" }),
    rawGoogleParts: [signedPart],
    googleThoughtSignature: "sig-real",
    wireIndex: 1,
  };
  const unsigned: SignedCore = {
    id: "m2",
    role: "assistant",
    contentType: "tool-call",
    toolName: "read",
    toolCallId: "call_2",
    text: JSON.stringify({ path: "b" }),
    rawGoogleParts: [unsignedPart],
    wireIndex: 1,
  };
  const messages: SignedCore[] = [
    { ...user("m0", "start"), wireIndex: 0 },
    signed,
    unsigned,
    { ...result("m3", "call_1"), wireIndex: 2 },
    { ...result("m4", "call_2"), wireIndex: 2 },
    { ...user("m5", "continue"), wireIndex: 3 },
  ];
  const state = stateWithBlock("b1", ["m1"]);

  const pruned = prune(messages, state) as SignedCore[];
  const healed = pruned.find((m) => m.id === "m2");
  assert.ok(healed, "unsigned sibling survives the fold");
  assert.notEqual(healed, unsigned, "healing shallow-copies the message");
  assert.equal(healed.googleThoughtSignature, "sig-real");
  assert.deepEqual(healed.rawGoogleParts?.[0], {
    functionCall: { name: "read", args: { path: "b" }, id: "call_2" },
    thoughtSignature: "sig-real",
  });
  assert.equal(unsigned.googleThoughtSignature, undefined, "original sidecar untouched");
  assert.equal(
    (unsignedPart as { thoughtSignature?: string }).thoughtSignature,
    undefined,
    "original raw part untouched",
  );

  const outbound = coreToGoogle(pruned as BiliMessage[]);
  const modelPart = outbound
    .filter((c) => c.role === "model")
    .flatMap((c) => c.parts)
    .find((p) => p.functionCall?.id === "call_2");
  assert.ok(modelPart, "healed sibling reaches the Google wire");
  assert.equal(modelPart.thoughtSignature, "sig-real");
});

test("prune keeps an unsplit signed sibling turn byte-identical", () => {
  const signed: SignedCore = {
    ...call("m2", "call_1", "sig-real"),
    wireIndex: 2,
  };
  const unsigned: SignedCore = {
    ...call("m3", "call_2"),
    wireIndex: 2,
  };
  const messages: SignedCore[] = [
    { ...user("m0", "start"), wireIndex: 0 },
    { ...user("m1", "older"), wireIndex: 1 },
    signed,
    unsigned,
    { ...result("m4", "call_1"), wireIndex: 3 },
    { ...result("m5", "call_2"), wireIndex: 3 },
    { ...user("m6", "next"), wireIndex: 4 },
  ];
  const state = stateWithBlock("b1", ["m1"]);

  const pruned = prune(messages, state) as SignedCore[];
  const keptSigned = pruned.find((m) => m.id === "m2");
  const keptUnsigned = pruned.find((m) => m.id === "m3");
  assert.equal(keptSigned, signed, "visible signed call is not copied");
  assert.equal(keptUnsigned, unsigned, "visible unsigned sibling is not copied");
  assert.equal(keptUnsigned?.googleThoughtSignature, undefined);

  const modelParts = (msgs: CoreMessage[]) =>
    coreToGoogle(msgs as BiliMessage[])
      .filter((c) => c.role === "model")
      .flatMap((c) => c.parts);
  assert.deepEqual(modelParts(pruned), modelParts(messages));
});
