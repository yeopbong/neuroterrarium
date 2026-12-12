import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import vm from 'node:vm';
import ts from 'typescript';
import { PositionSamples } from './src/tracking.ts';

const sourceURL = process.env.NEUROTERRARIUM_CANVAS_SOURCE
  || new URL('./src/main.ts', import.meta.url);
const source = readFileSync(sourceURL, 'utf8');
const ast = ts.createSourceFile('main.ts', source, ts.ScriptTarget.Latest, true, ts.ScriptKind.TS);
const names = new Set(['resize', 'geometry', 'drawWorld', 'drawFly', 'draw', 'drawSenses', 'worldLocation']);
const declarations = ast.statements.filter(node => ts.isFunctionDeclaration(node) && names.has(node.name?.text));
assert.equal(declarations.length, names.size);
const code = ts.transpileModule(declarations.map(node => node.getText(ast)).join('\n'), {
  compilerOptions: { target: ts.ScriptTarget.ES2022 },
}).outputText;
const recording = JSON.parse(readFileSync(new URL('./public/representative-replay.json', import.meta.url), 'utf8'));

function harness({ fork = false } = {}) {
  const frame = structuredClone(recording.frames[80]);
  assert.equal(frame.world.bodies.length, 10);
  frame.paused = true;
  if (fork) frame.fork = structuredClone(frame);
  const calls = [];
  const pendingFrames = [];
  const context = new Proxy({}, {
    get(_target, property) {
      if (property === 'createRadialGradient' || property === 'createLinearGradient') {
        return (...args) => {
          assert.ok(args.every(Number.isFinite), 'Gradient geometry must be finite');
          if (property === 'createRadialGradient') assert.ok(args[2] >= 0 && args[5] >= 0);
          calls.push([property, ...args]);
          return { addColorStop() {} };
        };
      }
      return (...args) => {
        if (property === 'ellipse') {
          assert.ok(args.slice(0, 7).every(Number.isFinite));
          assert.ok(args[2] >= 0 && args[3] >= 0, 'Canvas ellipse radii cannot be negative');
        }
        if (property === 'arc') assert.ok(Number.isFinite(args[2]) && args[2] >= 0);
        calls.push([property, ...args]);
      };
    },
    set() { return true; },
  });
  const branch = { value: 'left' };
  const sandbox = {
    samples: new PositionSamples(), ctx: context, sctx: context, cw: 800, ch: 600, dpr: 1, devicePixelRatio: 1,
    state: frame, selected: 0, inspectionBranch: 'left',
    replay: false, replayPlaying: false, frames: [], lastReplayTick: 0,
    performance: { now: () => 0 },
    requestAnimationFrame(callback) { pendingFrames.push(callback); },
    $(id) { assert.equal(id, 'branch'); return branch; },
    canvas: { getBoundingClientRect: () => ({ left: 10, top: 20, width: sandbox.cw, height: sandbox.ch }) },
    sense: { width: 257, height: 150, getBoundingClientRect: () => ({ width: 257, height: 150 }) },
  };
  vm.createContext(sandbox);
  vm.runInContext(code, sandbox);
  return { sandbox, calls, pendingFrames, branch };
}

for (const fork of [false, true]) {
  test(`${fork ? 'fork' : 'single world'} animation survives hidden and small surfaces, then draws again`, () => {
    const { sandbox, calls, pendingFrames } = harness({ fork });
    const stateBefore = JSON.stringify(sandbox.state);
    // The browser can report zero dimensions during a resize or while hidden.
    const smallWidth = fork ? 136 : 68;
    for (const [width, height] of [[0, 600], [smallWidth, 600], [800, 0], [800, 68], [0, 0]]) {
      sandbox.cw = width; sandbox.ch = height;
      calls.length = 0;
      const callback = pendingFrames.shift() || sandbox.draw;
      callback();
      assert.equal(pendingFrames.length, 1, 'A non-renderable frame must still schedule the next frame');
      assert.equal(calls.filter(call => call[0] === 'ellipse').length, 0);
    }
    sandbox.cw = 934; sandbox.ch = 483;
    calls.length = 0;
    pendingFrames.shift()();
    assert.equal(pendingFrames.length, 1);
    assert.ok(calls.filter(call => call[0] === 'ellipse').length >= (fork ? 20 : 10),
      'Restoring the viewport must draw actual recorded bodies without another simulation action');
    assert.equal(JSON.stringify(sandbox.state), stateBefore, 'Rendering must not mutate simulation state');
  });
}

test('pointer input rejects surfaces too small to render without changing the inspection branch', () => {
  const { sandbox, branch } = harness({ fork: true });
  for (const [width, height] of [[0, 600], [136, 600], [800, 0], [800, 68]]) {
    sandbox.cw = width; sandbox.ch = height;
    for (const clientX of [10, width + 10]) {
      assert.equal(sandbox.worldLocation({ clientX, clientY: 30 }), null);
      assert.equal(sandbox.inspectionBranch, 'left');
      assert.equal(branch.value, 'left');
    }
  }
});

test('valid pointer geometry retains both fork coordinates and branch selection', () => {
  const { sandbox, branch } = harness({ fork: true });
  sandbox.cw = 1200; sandbox.ch = 700;
  for (const [clientX, expectedBranch] of [[310, 'left'], [910, 'right']]) {
    const result = sandbox.worldLocation({ clientX, clientY: 370 });
    assert.ok(Math.abs(result.x - sandbox.state.world.width / 2) < 1e-12);
    assert.ok(Math.abs(result.y - sandbox.state.world.height / 2) < 1e-12);
    assert.equal(sandbox.inspectionBranch, expectedBranch);
    assert.equal(branch.value, expectedBranch);
  }
});

test('drawable geometry preserves the existing margin and projection', () => {
  const { sandbox } = harness();
  sandbox.ch = 700;
  const world = sandbox.state.world;
  const actual = sandbox.geometry(world, 600, 600);
  const expectedScale = Math.min((600 - 68) / world.width, (700 - 68) / world.height);
  assert.equal(actual.scale, expectedScale);
  assert.equal(actual.x, 600 + (600 - world.width * expectedScale) / 2);
  assert.equal(actual.y, (700 - world.height * expectedScale) / 2);
  assert.equal(actual.width, world.width * expectedScale);
  assert.equal(actual.height, world.height * expectedScale);
});

test('paused observation resize repaints the selected branch after its bitmap is cleared', () => {
  const { sandbox, calls, pendingFrames } = harness({ fork: true });
  sandbox.state.selected = structuredClone(recording.frames[80].panels[0]);
  sandbox.state.fork.selected = structuredClone(recording.frames[80].panels[6]);
  for (const name of ['width', 'height']) {
    let dimension = sandbox.sense[name];
    Object.defineProperty(sandbox.sense, name, {
      get: () => dimension,
      set(value) { dimension = value; calls.length = 0; },
    });
  }
  const stateBefore = JSON.stringify(sandbox.state);
  for (const branch of ['left', 'right']) for (const ratio of [1, 2]) {
    sandbox.inspectionBranch = branch;
    sandbox.devicePixelRatio = ratio;
    sandbox.dpr = ratio;
    sandbox.sense.width = 257 * ratio;
    sandbox.sense.height = 150 * ratio;
    const observation = (branch === 'right' ? sandbox.state.fork : sandbox.state).selected.observation;
    sandbox.drawSenses(observation);
    const expected = calls.filter(call => call[0] === 'arc');
    assert.equal(expected.length, 48);
    sandbox.resize();
    assert.deepEqual(calls.filter(call => call[0] === 'arc'), expected,
      'Resize must restore all directional values without a Step or fresh backend state');
    assert.equal(JSON.stringify(sandbox.state), stateBefore);
    assert.equal(pendingFrames.length, 0, 'Resizing the inspector must not advance the animation clock');
  }
});

test('Guess is addressed to the inspected branch and selected fly', async () => {
  const fn = ast.statements.find(node => ts.isFunctionDeclaration(node) && node.name?.text === 'command');
  const js = ts.transpileModule(fn.getText(ast), { compilerOptions:{ target:ts.ScriptTarget.ES2022 } }).outputText;
  for (const inspectionBranch of ['left','right']) {
    const messages = [];
    const sandbox = {
      replay:false, inspectionBranch, selected:6, poll:async()=>{},
      fetch:async (url, init) => {
        assert.equal(url,'/api/command');
        messages.push(JSON.parse(init.body));
        return {ok:true,json:async()=>({})};
      },
      message:val=>assert.fail(val),
    };
    vm.createContext(sandbox);
    vm.runInContext(js,sandbox);
    await sandbox.command({type:'guess',guess:'recurrent'});
    assert.deepEqual(messages,[{type:'guess',guess:'recurrent',selected:6,branch:inspectionBranch}]);
  }
});
