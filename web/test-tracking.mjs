import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import { compare, degrees, PositionSamples } from './src/tracking.ts';

const recording = JSON.parse(readFileSync(new URL('./public/representative-replay.json',import.meta.url),'utf8'));
const frames = recording.frames;
const point = (frame,index) => {
  const {x,y} = frame.world.bodies[index];
  return {x,y,t:frame.simulation_time};
};

test('pausing and drawing do not append samples or interpolate through gaps', () => {
  const track = new PositionSamples();
  const original = JSON.stringify(frames[10]);
  for (const i of [10,10,10,16,25,25]) track.observe(frames[i],2);
  assert.deepEqual(track.read('left'), [10,16,25].map(i=>point(frames[i],2)));
  const calls = [];
  const ctx = {save(){},restore(){},beginPath(){},arc(x,y){calls.push([x,y])},fill(){},stroke(){}};
  const view = {x:5,y:10,scale:2};
  track.paint(ctx,view,'left',2);
  assert.deepEqual(calls,[10,16].map(i=>[5+2*point(frames[i],2).x,10+2*point(frames[i],2).y]));
  track.paint(ctx,view,'left',3);
  track.paint(ctx,view,'right',2);
  track.visible = false;
  track.paint(ctx,view,'left',2);
  assert.equal(calls.length,2);
  assert.equal(JSON.stringify(frames[10]),original);
});

test('seeking uses only the selected fly and its recorded past', () => {
  const track = new PositionSamples();
  for (const [index,cursor] of [[0,120],[4,11],[5,39],[7,0],[2,159],[2,100]]) {
    track.seek(frames,cursor,index);
    assert.deepEqual(track.read('left'),frames.slice(Math.max(0,cursor-40),cursor+1).map(f=>point(f,index)));
  }
  track.seek(frames,frames.length,9);
  assert.deepEqual(track.read('left'),[]);
});

test('reset, fork changes and discontinuities never bridge previous positions', () => {
  const track = new PositionSamples();
  const next = structuredClone(frames[12]);
  for (let i=1;i<12;i++) track.observe(frames[i],1);
  track.observe(next,2);
  assert.deepEqual(track.read('left'),[point(next,2)]);
  next.fork=structuredClone(frames[12]);
  track.observe(next,2);
  assert.deepEqual(track.read('right'),[point(next,2)]);
  next.fork.world.bodies[2].x+=2;
  track.observe(next,2);
  assert.deepEqual(track.read('right'),[point(next.fork,2)]);
  next.fork.simulation_time+=.1;
  track.observe(next,2);
  assert.equal(track.read('left').length+track.read('right').length,0);
  assert.equal(compare(next,2),null);
  next.simulation_time=next.fork.simulation_time;
  track.observe(next,2);
  next.events.push({type:'fork_close',time:next.simulation_time});
  next.simulation_time+=.1;
  next.fork.simulation_time=next.simulation_time;
  track.observe(next,2);
  assert.deepEqual(track.read('right'),[point(next.fork,2)]);
  track.observe(frames[20],2);
  assert.deepEqual(track.read('right'),[]);
  track.observe(frames[0],2);
  assert.deepEqual(track.read('left'),[point(frames[0],2)]);
  track.clear();
  assert.deepEqual(track.read('left'),[]);
});

test('track storage is capped at 201 observed endpoints and four simulated seconds', () => {
  const track = new PositionSamples();
  const next = structuredClone(frames[0]);
  for (let i=0; i<=300; i++) {
    next.simulation_time=i*.02;
    track.observe(next,5);
    assert.ok(track.read('left').length<=201);
  }
  assert.equal(track.read('left').length,201);
  next.simulation_time+=4.01;
  track.observe(next,5);
  assert.deepEqual(track.read('left'),[point(next,5)]);
});

test('body heading is clockwise from screen right and deltas use right minus left', () => {
  assert.deepEqual([0,Math.PI/2,-Math.PI/2,Math.PI,2*Math.PI].map(degrees),[0,90,270,180,0]);
  const pair = structuredClone(frames[32]);
  pair.fork=structuredClone(pair);
  const i=3;
  const left=pair.world.bodies[i], right=pair.fork.world.bodies[i];
  right.x+=3;
  right.y+=4;
  right.action[2]=0;
  right.collisions+=5;
  right.food+=1;
  right.energy-=.01;
  right.speed-=.5;
  const values=compare(pair,i);
  assert.ok(Math.abs(values.separation-5)<1e-12);
  assert.deepEqual(values.rows.map(row=>row.delta),
    [right.speed-left.speed,-left.action[2],right.energy-left.energy,right.food-left.food,5]);
  assert.equal(compare(pair,4).separation,0);
  pair.fork.world.bodies[i].x=NaN;
  assert.equal(compare(pair,i),null);
  assert.equal(compare(frames[20],i),null);
});
