/** Observed positions only. Rendering never feeds values back into the world. */
type Body = {
  x: number; y: number; speed: number; heading: number; food: number;
  energy: number; collisions: number; action: number[];
};
type Capture = {
  simulation_time: number; scenario: string;
  world: { width: number; height: number; bodies: Body[] };
  events: { time: number; type: string }[];
  fork?: Capture;
};
type Point = { t: number; x: number; y: number };
type Projection = { x: number; y: number; scale: number };
type Side = 'left' | 'right';
const duration = 4;
const capacity = 201; // Endpoints included at the 20 ms action period.

function sample(frame: Capture, index: number): Point | null {
  const { world, simulation_time: t } = frame;
  const body = world.bodies[index];
  if (!body || ![t, body.x, body.y, world.width, world.height].every(Number.isFinite)
      || t < 0 || body.x < 0 || body.y < 0 || body.x > world.width || body.y > world.height)
    return null;
  return { t, x: body.x, y: body.y };
}

function boundary(frame: Capture): string {
  // A fork may be closed and replaced between separate displayed samples.
  return frame.events.filter(e => ['reset','scenario','fork','fork_close'].includes(e.type))
    .map(e => e.type + '@' + e.time).join('/');
}

function key(frame: Capture, index: number): string {
  const w = frame.world;
  return JSON.stringify([frame.scenario, index, w.width, w.height, w.bodies.length,
    boundary(frame), frame.fork ? boundary(frame.fork) : null]);
}

function aligned(frame: Capture): boolean {
  const other = frame.fork;
  return !other || (other.simulation_time === frame.simulation_time &&
    frame.scenario === other.scenario && other.world.width === frame.world.width &&
    other.world.height === frame.world.height && other.world.bodies.length === frame.world.bodies.length);
}

export class PositionSamples {
  private identity = '';
  private index = -1;
  private points: Record<Side, Point[]> = { left: [], right: [] };
  visible = true;

  clear() {
    this.identity = '';
    this.index = -1;
    this.points = { left: [], right: [] };
  }

  read(side: Side): readonly Point[] {
    return this.points[side];
  }

  observe(frame: Capture, index: number) {
    const left = sample(frame, index), right = frame.fork && sample(frame.fork, index);
    if (!left || (frame.fork && !right) || !aligned(frame)) {
      this.clear();
      return;
    }
    const identity = key(frame, index);
    const changed = (side: Side, p: Point) => {
      const previous = this.points[side].at(-1);
      return previous && (p.t < previous.t ||
        (p.t === previous.t && (p.x !== previous.x || p.y !== previous.y)));
    };
    if (identity !== this.identity || changed('left', left) || (right && changed('right', right)))
      this.clear();
    this.identity = identity;
    this.index = index;
    this.add('left', left);
    if (right) this.add('right', right);
  }

  private add(side: Side, point: Point) {
    const list = this.points[side];
    if (list.at(-1)?.t === point.t) return;
    list.push(point);
    while (list.length > capacity || point.t - list[0].t > duration + 1e-9) list.shift();
  }

  seek(frames: readonly Capture[], cursor: number, index: number) {
    // Rebuild from the recorded prefix, independent of playback or seek order.
    this.clear();
    if (!Number.isInteger(cursor) || cursor < 0 || cursor >= frames.length) return;
    for (let i = Math.max(0, cursor - capacity + 1); i <= cursor; i++)
      this.observe(frames[i], index);
  }

  paint(ctx: CanvasRenderingContext2D, view: Projection, side: Side, index: number) {
    if (!this.visible || this.index !== index) return;
    const points = this.points[side];
    const latest = points.at(-1);
    if (!latest) return;
    ctx.save();
    ctx.fillStyle = side === 'left' ? '#ffeaaf' : '#b5f2f4';
    ctx.strokeStyle = '#122a20';
    ctx.lineWidth = .7;
    // Draw observed points only. The fly itself marks the latest sample.
    for (const p of points) {
      if (p === latest) break;
      const freshness = Math.max(0, 1 - (latest.t - p.t) / duration);
      ctx.globalAlpha = .18 + .65 * freshness;
      ctx.beginPath();
      ctx.arc(view.x + p.x * view.scale, view.y + p.y * view.scale, .9 + .95 * freshness, 0, Math.PI*2);
      ctx.stroke();
      ctx.fill();
    }
    ctx.restore();
  }
}

const fields = [
  ['Speed', (b: Body) => b.speed, 2],
  ['Surge', (b: Body) => b.action?.[2], 3],
  ['Energy', (b: Body) => b.energy, 4],
  ['Food', (b: Body) => b.food, 3],
  ['Contacts', (b: Body) => b.collisions, 0],
] as const;

export function compare(frame: Capture, index: number) {
  const fork = frame.fork;
  if (!fork || !aligned(frame) || !sample(frame,index) || !sample(fork,index)) return null;
  const left = frame.world.bodies[index], right = fork.world.bodies[index];
  return {
    separation: Math.hypot(right.x-left.x, right.y-left.y),
    rows: fields.map(([label, read, places]) => {
      const a = read(left), b = read(right);
      return { label, places, a, b, delta: b-a };
    }),
  };
}

export function degrees(heading: number) {
  return ((heading * 180 / Math.PI) % 360 + 360) % 360;
}

function numeric(n: number, decimals: number, signed = false) {
  if (!Number.isFinite(n)) return '—';
  if (signed && n !== 0 && Number(n.toFixed(decimals)) === 0)
    return (n > 0 ? '+' : '') + n.toExponential(1);
  return (signed && n > 0 ? '+' : '') + n.toFixed(decimals);
}

// Top view in the same coordinates as the habitat. The contours are illustrative.
const lens = `<svg viewBox="-52 -52 104 104" aria-hidden="true">
  <defs>
    <radialGradient id="field"><stop stop-color="#4b6851"/><stop offset="1" stop-color="#233c34"/></radialGradient>
    <linearGradient id="shell" x1="0" y1="0" x2="0" y2="1">
      <stop stop-color="#704529"/><stop offset=".4" stop-color="#efbf70"/><stop offset="1" stop-color="#855125"/>
    </linearGradient>
    <radialGradient id="eye" cx=".32" cy=".26"><stop stop-color="#ffd29c"/><stop offset=".35" stop-color="#da7346"/><stop offset="1" stop-color="#7c271c"/></radialGradient>
    <g id="fly-side">
      <path d="M7 4 L13 16 L25 20 M2 6 L-2 20 L-13 26 M-6 5 L-17 18 L-31 19"
        fill="none" stroke="#171c10" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"/>
      <path d="M20 2 Q28 4 30 9" fill="none" stroke="#e1c688" stroke-width="1.2"/>
    </g>
    <g id="fly-wing" stroke="#c4e7dc" stroke-width=".7">
      <path d="M3 6 C-24 1 -40 13 -31 16 Q-16 21 3 6Z" fill="#d6e9e4" fill-opacity=".55"/>
      <path d="M2 6 L-29 15 M-15 7 L-17 12 L-13 16 M-27 9 L-24 14" fill="none"/>
    </g>
  </defs>
  <circle r="47" fill="url(#field)" stroke="#58705e"/>
  <path d="M0 -46v6 M46 0h-6 M0 46v-6 M-46 0h6" stroke="#9db198"/>
  <g id="observed-heading" style="visibility:hidden">
    <path d="M38 -4 L46 0 L38 4Z" fill="#f7de91"/>
    <use href="#fly-side"/><use href="#fly-side" transform="scale(1 -1)"/>
    <ellipse cx="-10" rx="15" ry="8" fill="url(#shell)" stroke="#462f1d"/>
    <path d="M-20 -5 Q-17 0 -20 5 M-14 -7 Q-11 0 -14 7 M-8 -7 Q-5 0 -8 7" stroke="#4a3423" stroke-width="2.6" fill="none"/>
    <ellipse cx="16" rx="7" ry="8" fill="#c99b54" stroke="#4a3423"/>
    <ellipse cx="17" cy="5" rx="5" ry="4" fill="url(#eye)"/>
    <ellipse cx="17" cy="-5" rx="5" ry="4" fill="url(#eye)"/>
    <use href="#fly-wing"/><use href="#fly-wing" transform="scale(1 -1)"/>
    <ellipse cx="5" rx="9" ry="8" fill="url(#shell)" stroke="#55371e"/>
    <path d="M1 -4 L9 -4 M1 4 L9 4" stroke="#55371e" stroke-width="1.1"/>
  </g>
</svg>`;

export function mountTracking(host: HTMLElement, samples: PositionSamples) {
  host.innerHTML = `<div class="heading-card">
    ${lens}
    <div class="reading"><div id="heading-value">—</div>
      <small>Clockwise from right</small><span id="speed-value">—</span>
    </div>
    <button type="button" id="trail-toggle" aria-pressed="true" aria-controls="terrarium"
      title="Show observed positions over the past 4 seconds of simulation">Trail</button>
    <div id="trail-caption"></div>
    </div>
    <section id="pair" hidden>
      <h2>Same fly in both worlds</h2>
      <div id="separation"></div>
      <table><thead><tr><th scope="col">Measure</th><th scope="col">Left</th>
        <th scope="col">Right</th><th scope="col">R − L</th></tr></thead>
        <tbody>${fields.map(([field]) => `<tr><th scope="row">${field}</th><td></td><td></td><td></td></tr>`).join('')}</tbody>
      </table>
    </section>`;
  const byId = (name: string) => host.querySelector<HTMLElement>('#'+name)!;
  const toggle = byId('trail-toggle');
  const caption = byId('trail-caption');
  const fly = host.querySelector<SVGGElement>('#observed-heading')!;
  const table = host.querySelector('table')!;
  const cells = Array.from(table.querySelectorAll('td'));
  const label = () => {
    const n = samples.read('left').length;
    toggle.setAttribute('aria-pressed', String(samples.visible));
    caption.textContent = samples.visible
      ? `${n} sample${n===1?'':'s'} · last 4 s` : 'Trail hidden';
  };
  toggle.onclick = () => { samples.visible = !samples.visible; label(); };
  return (frame: Capture, index: number, side: Side) => {
    const active = side === 'right' ? frame.fork : frame;
    const b = active?.world.bodies[index];
    const angle = b && Number.isFinite(b.heading) ? degrees(b.heading) : null;
    fly.style.visibility = angle === null ? 'hidden' : 'visible';
    if (angle !== null) fly.setAttribute('transform', `rotate(${angle})`);
    byId('heading-value').textContent = angle === null ? '—' : (Math.round(angle*10)%3600/10).toFixed(1)+'°';
    byId('speed-value').textContent = b ? 'Speed '+numeric(b.speed,2)+' u/s' : '—';
    label();
    byId('pair').hidden = !frame.fork;
    const data = compare(frame,index);
    table.hidden = !data;
    byId('separation').textContent = data
      ? 'Separation '+(data.separation > 0 && data.separation < .0005 ? '<0.001' : numeric(data.separation,3))+' u' : 'Matched sample unavailable';
    data?.rows.forEach(({a,b,delta,places}, i) => {
      cells[3*i].textContent = numeric(a,places);
      cells[3*i+1].textContent = numeric(b,places);
      cells[3*i+2].textContent = numeric(delta,places,true);
      cells[3*i].title = Number.isFinite(a) ? String(a) : 'Unavailable';
      cells[3*i+1].title = Number.isFinite(b) ? String(b) : 'Unavailable';
      cells[3*i+2].title = Number.isFinite(delta) ? String(delta) : 'Unavailable';
    });
  };
}
