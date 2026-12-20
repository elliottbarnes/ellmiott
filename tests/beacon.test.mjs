import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import test from 'node:test';
import {TinyGPT} from '../site/engine.js';
import {beaconText, runBeacon} from '../site/beacon.js';
import {prepareCorpus} from '../site/trainer-core.js';

const checkpoint = JSON.parse(await readFile(new URL('../site/models/beacon.json', import.meta.url)));
const model = new TinyGPT(checkpoint);

test('the published action model switches once, reads the result and stops', () => {
  assert.deepEqual(model.vocab, prepareCorpus(beaconText()).vocab);
  for (const night of [false, true]) {
    const {trace, lit, reason} = runBeacon(model, night, !night, true);
    assert.equal(reason, 'done');
    assert.equal(lit, night);
    assert.deepEqual(trace.map(item => item.token), [night ? '+' : '-', '.']);
    assert.equal(trace[1].observation, night ? 'night 1>' : 'day 0>');
    assert.equal(trace[1].tool, undefined);
    assert.equal(runBeacon(model, night, night, true).trace.length, 1);
  }
});

test('withholding tool access preserves the prediction and the initial light', () => {
  const {trace, reason, lit} = runBeacon(model, true, false, false);
  assert.equal(reason, 'blocked');
  assert.equal(trace.length, 1);
  assert.equal(trace[0].token, '+');
  assert.equal(trace[0].tool, undefined);
  assert.equal(lit, false);
});

test('the harness handles bad commands, premature stops and repeated calls', () => {
  const always = token => ({vocab: [token], inspect: () => ({baseProbabilities: [1]})});
  assert.equal(runBeacon(always('x'), true, false, true).reason, 'invalid');
  assert.equal(runBeacon(always('.'), true, false, true).reason, 'early');
  const result = runBeacon(always('+'), true, false, true);
  assert.equal(result.reason, 'limit');
  assert.equal(result.trace.length, 3);
});
