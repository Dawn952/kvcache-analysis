'use strict';

const assert = require('node:assert/strict');
const test = require('node:test');
const { calculate, calculateK3, estimateCapacity } = require('../model');

const input = 128 * 1024;
const draft = { draftKind: 'gqa', spec: 3 };
const a5Local = { platform: 'a5', dp: 64, tp: 1, dcp: 1, customParallel: true };

test('A5 LocalTP uses the wider draft block for all 17 blocks', () => {
  const value = calculate(input, { ...a5Local, ...draft });
  assert.equal(value.historyIds, 12);
  assert.equal(value.stateIds, 3);
  assert.equal(value.swa.blocks, 2);
  assert.equal(value.localBlock, 11904);
  assert.equal(value.regions.main + value.regions.index, 225128448);
  assert.equal(value.bytesPerId, 243793920);
  assert.equal(value.swa.bytes, 487587840);
  assert.equal(value.bytes, 4144496640);
  assert.equal(value.rows.at(-2).bytes, 279982080);
});

test('A5 DCP8 uses the wider main block for all 16 blocks', () => {
  const value = calculate(input, { platform: 'a5', dcp: 8, ...draft });
  assert.equal(value.historyIds, 11);
  assert.equal(value.stateIds, 3);
  assert.equal(value.localBlock, 1536);
  assert.equal(value.swa.kvBytesPerBlock, 3932160);
  assert.equal(value.bytesPerId, 29048832);
  assert.equal(value.bytes / 2 ** 20, 443.25);
});

test('A3 and A5 presets and LocalTP agree across the breakdown and capacity tools', () => {
  const topologies = [
    { platform: 'a3', dcp: 16 },
    { platform: 'a5', dcp: 8 },
    { platform: 'a5', dcp: 1 },
    { platform: 'a3', dp: 128, tp: 1, dcp: 1, customParallel: true },
    a5Local,
  ];
  const budgetBytes = 64 * 2 ** 30;
  for (const topology of topologies) {
    for (const requestedBlock of [384, 768, 1536, 640]) {
      for (const swaBlocks of [1, 2, 3]) {
        for (const swaDtype of ['BF16', 'FP8']) {
          for (const recover of [true, false]) {
            const options = { ...topology, ...draft, requestedBlock, swaBlocks, swaDtype, recover, generation: 888 };
            const value = calculate(13201, options);
            const rate = Math.max(value.regions.main + value.regions.index, value.swa.kvBytesPerBlock);
            assert.equal(value.swa.tokensPerBlock, value.localBlock);
            assert.equal(value.swa.bytesPerBlock, rate);
            assert.equal(value.bytes, (value.historyIds + value.stateIds + swaBlocks) * rate);
            assert.equal(value.rows.reduce((sum, row) => sum + row.bytes, 0), value.bytes);
            assert.equal(calculate(13201, { ...options, swaWindow: 4096 }).bytes, value.bytes);
            for (const prefixPercent of [0, 100]) {
              const result = estimateCapacity(value, { budgetBytes, prefixPercent, prefixCount: 2 });
              const usedBlocks = result.count * (result.privateBlocks + swaBlocks) + result.activePrefixes * result.sharedBlocks;
              assert.equal(result.usedBytes, usedBlocks * rate);
              assert.ok(result.usedBytes <= budgetBytes);
              assert.ok(result.usedBytes + (result.privateBlocks + swaBlocks) * rate > budgetBytes);
            }
          }
        }
      }
    }
  }
});

test('K3.1 MLA, DSpark off, and K3 retain their existing results', () => {
  const mla = calculate(input, { platform: 'a5', dcp: 8, spec: 3 });
  assert.equal(mla.swa, undefined);
  assert.equal(mla.bytes, 530546688);
  const off = calculate(input, { platform: 'a5', dcp: 8, spec: 0, draftKind: 'gqa' });
  assert.deepEqual(off, calculate(input, { platform: 'a5', dcp: 8, spec: 0 }));
  const k3 = calculateK3(input, { platform: 'a5', dcp: 1, spec: 3, recover: false, draftKind: 'gqa' });
  assert.equal(k3.swa, undefined);
  assert.ok(k3.draftInfo.ids > 0);
});
