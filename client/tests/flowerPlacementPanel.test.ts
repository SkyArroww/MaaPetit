import { act, createElement } from 'react';
import type { Root } from 'react-dom/client';
import { afterEach, beforeEach, expect, it, vi } from 'vitest';
import { FlowerPlacementPanel } from '@/components/FlowerPlacementPanel';
import { FlowerWorkbenchModal } from '@/components/FlowerWorkbenchModal';
import { dispatchWorkbenchProgressReload } from '@/hooks/useSaveWorkbenchProgress';
import i18n from '@/i18n';
import { FLOWER_INVENTORY_KEY } from '@/utils/flowerBoard';
import { getFlowerIconName, summarizeFlowerLayout, TRIAL_RECIPES } from '@/utils/flowerHybrid';
import { JOURNAL_KEY, LEDGER_KEY, type GardenSnapshot, type Observation } from '@/utils/flowerJournal';
import { getColorName, getFlowerDisplayName } from '@/utils/flowerLabels';
import { defaultFlowerPlan, FLOWER_PLAN_KEY } from '@/utils/flowerPlan';
import { inspectFlowerLayout } from '@/utils/flowerSolver';
import type { FlowerReply, FlowerRequest } from '@/workers/flowerSolver.worker';
import { makeWorkbenchDom, WorkbenchElement, WorkbenchEvent } from './stubs/workbenchDom';

const host = vi.hoisted(() => ({
  run: vi.fn<typeof import('@/services/workbenchTask').runWorkbenchTask>(),
  invoke: vi.fn(),
}));
vi.mock('@/services/workbenchTask', () => ({ runWorkbenchTask: host.run }));
vi.mock(import('@tauri-apps/api/core'), async original => ({
  ...await original(),
  invoke: host.invoke,
  convertFileSrc: (path, scheme = 'asset') => scheme + '://localhost/' + path,
}));
vi.mock('@/components/FlowerBreedingChart', () => ({ FlowerBreedingChart: () => null }));

let root: Root;
let dom: ReturnType<typeof makeWorkbenchDom>;

beforeEach(async () => {
  host.run.mockReset();
  host.invoke.mockReset();
  dom = makeWorkbenchDom();
  Object.assign(dom.document.defaultView, { __TAURI__: {}, setTimeout, clearTimeout });
  vi.stubGlobal('navigator', { platform: 'Win32', userAgent: '' });
  vi.stubGlobal('IS_REACT_ACT_ENVIRONMENT', true);
  vi.stubGlobal('document', dom.document);
  vi.stubGlobal('window', dom.document.defaultView);
  vi.stubGlobal('HTMLElement', WorkbenchElement);
  vi.stubGlobal('requestAnimationFrame', dom.scheduleFrame);
  vi.stubGlobal('cancelAnimationFrame', dom.cancelFrame);
  const { createRoot } = await import('react-dom/client');
  root = createRoot(dom.document.body.appendChild(dom.document.createElement('div')) as unknown as HTMLElement);
});

afterEach(async () => {
  await act(async () => root.unmount());
  vi.useRealTimers();
  vi.unstubAllGlobals();
});

const button = (key: string) => dom.document.body.elements('button')
  .find(el => el.textContent.trim() === i18n.t(`flowerWorkbench.${key}`));
const flower = { family: 'winter_adonis', color: 'cream' } as const;

function panel(rows = 3, cols = 3, blocked = false) {
  const cells = Array(rows * cols).fill(null);
  cells[1] = cells[2] = flower;
  const obstacles = Array(rows * cols).fill(false);
  obstacles[1] = true;
  obstacles[2] = blocked;
  act(() => root.render(createElement(FlowerPlacementPanel, {
    rows, cols, cells, obstacles, computing: false, reserve: { 奶黄冰凌花: 2 },
  })));
}

it.each(['web', 'linux'])('disables scanning and placement on %s', platform => {
  if (platform === 'web') Reflect.deleteProperty(window, '__TAURI__');
  else vi.stubGlobal('navigator', { platform: 'Linux', userAgent: '' });
  panel();
  expect(button('placement.check')!.matches(':disabled')).toBe(true);
  expect(button('placement.start')!.matches(':disabled')).toBe(true);
});

it('requires a non-obstacle flower and at most 15 cells per side without blocking scans', () => {
  panel(15, 15);
  expect(button('placement.start')!.matches(':disabled')).toBe(false);
  for (const [rows, cols] of [[3, 16], [16, 3]]) {
    panel(rows, cols);
    expect(button('placement.start')!.matches(':disabled')).toBe(true);
    expect(button('placement.check')!.matches(':disabled')).toBe(false);
    expect(dom.document.body.textContent).toContain(i18n.t('flowerWorkbench.placement.sizeLimit', { rows, cols, limit: 15 }));
  }
  panel(3, 3, true);
  expect(button('placement.start')!.matches(':disabled')).toBe(true);
});

const solve = () => act(() => { vi.advanceTimersByTime(75); });
const cell = (address: string) => dom.document.body.elements('button')
  .find(el => el.getAttribute('aria-label')?.startsWith(address + ' '))!;

async function openSimulator(values: Map<string, string>, worker?: new () => unknown) {
  // Use the real quick fallback unless the test supplies a worker.
  vi.useFakeTimers();
  vi.stubGlobal('Worker', worker);
  vi.stubGlobal('localStorage', { getItem: (key: string) => values.get(key) ?? null, setItem: values.set.bind(values) });
  await act(async () => root.render(createElement(FlowerWorkbenchModal, { open: true, onClose: vi.fn(), variant: 'page' })));
  solve();
}

async function openCustomGarden(garden?: GardenSnapshot) {
  const obstacles = Array(12).fill(false);
  obstacles[3] = true;
  const plan = { ...defaultFlowerPlan(), simFamily: 'winter_adonis', activeTargets: ['cream'],
    spaceMode: 'custom', customRows: 3, customCols: 4, customObstacles: obstacles };
  const stock = { 'winter_adonis:orange': 5, 'winter_adonis:white': 2 };
  const ledger = { 'winter_adonis:orange': { planted: 0, reserve: 2, picked: 0, reminder: 0, zero: false } };
  const values = new Map([
    [FLOWER_PLAN_KEY, JSON.stringify({ plan, showSimulator: true })],
    [FLOWER_INVENTORY_KEY, JSON.stringify(stock)], [LEDGER_KEY, JSON.stringify(ledger)],
  ]);
  if (garden) {
    const row: Observation = { garden, day: '2026-01-01', actual: [0, 0, 0, 0], predicted: 1, interference: false,
      byproducts: 0, version: '', weather: '', stage: '', guest: 0, npc: 0, watered: false, rate: 0.08 };
    values.set(JOURNAL_KEY, JSON.stringify([row]));
  }
  await openSimulator(values);
  return { values, obstacles };
}

it('submits the hand-painted grid with its original dimensions, obstacles and stock reserve', async () => {
  const { obstacles } = await openCustomGarden();
  act(() => button('clearGarden')!.click());
  expect(button('placement.start')!.matches(':disabled')).toBe(true);
  act(() => { cell('C2').dispatchEvent(Object.assign(new WorkbenchEvent('click'), { detail: 0 })); });
  expect(cell('C2').getAttribute('aria-label')).toContain(getFlowerDisplayName('winter_adonis', 'orange'));
  expect(button('placement.start')!.matches(':disabled')).toBe(false);

  host.run.mockResolvedValueOnce(undefined);
  await act(async () => button('placement.start')!.click());
  expect(host.run).toHaveBeenCalledOnce();
  const icon = getFlowerIconName('winter_adonis', 'orange');
  const cells = Array(12).fill(null);
  cells[6] = icon;
  expect(host.run.mock.calls[0][0].params).toMatchObject({
    mode: 'place', rows: 3, cols: 4, cells, obstacles, reserve: { [icon]: 2 },
  });
});

it('places the compact optimized garden after cancelling a continuation in the original search window', async () => {
  const family = 'winter_adonis';
  const plan = { ...defaultFlowerPlan(), simFamily: family, activeTargets: ['cream'], objective: 'max_expected' };
  const stock = { 'winter_adonis:orange': 47, 'winter_adonis:white': 45 };
  const ledger = { 'winter_adonis:orange': { planted: 0, reserve: 2, picked: 0, reminder: 0, zero: false } };
  let job!: FlowerRequest;
  let send!: (reply: FlowerReply) => void;
  class Solver {
    onmessage!: (event: { data: FlowerReply }) => void;
    postMessage(request: FlowerRequest) {
      job = request;
      send = data => act(() => this.onmessage({ data }));
    }
    terminate() {}
  }
  await openSimulator(new Map([
    [FLOWER_PLAN_KEY, JSON.stringify({ plan, showSimulator: true })],
    [FLOWER_INVENTORY_KEY, JSON.stringify(stock)], [LEDGER_KEY, JSON.stringify(ledger)],
  ]), Solver);
  const strict = dom.document.body.elements('label')
    .find(el => el.textContent.includes(i18n.t('flowerWorkbench.strictNoByproductLabel')))!.elements('input')[0];
  act(() => { Object.assign(strict, { checked: true }); strict.click(); });
  solve();
  expect(job.params).toMatchObject({ strictNoByproduct: true, colorCounts: { orange: 45, white: 45 } });

  // Captured 45 + 45 QUICK and DEEP layouts. No dependency on the search time budget.
  const layout = (lines: string[]) => {
    const cells = [...lines.join('')].map(c => c === '.' ? null :
      { family, color: c === 'o' ? 'orange' : 'white' } as const);
    return { rows: lines.length, cols: lines[0].length, cells, boundaryMode: job.params.boundaryMode,
      obstacles: Array(cells.length).fill(false), ...summarizeFlowerLayout(job.params, cells) };
  };
  const quick = layout([
    '.....w..........', '....o.o.o.o.....', '...w.w.w.w.w....', '..o.o.o.o.o.o...',
    '.w.w.w.w.w.w.w..', 'o.o.o.o.o.o.o.o.', '.w.w.w.w.w.w.w.w', '..o.o.o.o.o.o.o.',
    '.w.w.w.w.w.w.w..', '..o.o.o.o.o.o.o.', '.w.w.w.w.w.w.w..', '..o.o.o.o.o.o.o.',
    '...w.w.w.w.w.w..', '....o.o.o.o.o...', '.....w.w.w.w....', '......o.........',
  ]);
  send({ id: job.id, inputKey: job.inputKey, sequence: 1, kind: 'quick', layout: quick });
  expect(button('placement.start')!.matches(':disabled')).toBe(true);
  act(() => button('optimizeLayout')!.click());
  const rows = [
    '...o...........', '..www...wow....', '.ooo.o.o.owo...', 'www.w.w.w.wow..',
    'oo.o.o.o.o.o.o.', 'w.w.w.w.w.w.w.w', '.o.o.o.o.o.o.oo', '..w.w.w.w.w.www',
    '.o.o.o.o.o.o.o.', 'wow.w.w.w.w.w..', '.owo.o.o.o.o...', '..wow.w.w.w....',
    '...owo.o.o.....', '........w......',
  ];
  const edge = '.'.repeat(17);
  const deep = layout([edge, ...rows.map(row => '.' + row + '.'), edge]);
  const progress = { phase: 'search', rounds: 8, feasible: true, baselineReady: true, timedOut: true, proof: null } as const;
  const resume = { key: job.inputKey, baseline: quick, layoutKey: 'mock', rounds: 8, nextSeed: 8, peak: 22.81, seeds: [] };
  send({ id: job.id, inputKey: job.inputKey, sequence: 1, kind: 'complete',
    result: structuredClone({ layout: deep, progress, resume }) });
  expect(button('placement.start')!.matches(':disabled')).toBe(false);
  expect(dom.document.body.textContent).toContain(i18n.t('flowerWorkbench.placement.trimmed', {
    originalRows: 16, originalCols: 17, rows: 14, cols: 15,
  }));
  expect(cell('D1').getAttribute('aria-label')).toContain(getFlowerDisplayName(family, 'orange'));
  act(() => button('deep.resume')!.click());
  expect(job).toMatchObject({ mode: 'deep', baseline: deep, quick, resume });
  act(() => button('cancelOptimization')!.click());
  expect(button('placement.start')!.matches(':disabled')).toBe(false);
  act(() => button('copy.export_layout')!.click());
  const exported = JSON.parse(dom.document.body.elements('textarea')[0].value);
  const compact = layout(rows);
  expect(exported).toMatchObject({ rows: 14, cols: 15, cells: compact.cells.map(c => c?.color ?? null),
    obstacles: compact.obstacles, boundaryMode: 'open_grass' });
  const before = inspectFlowerLayout(job.params, deep);
  const after = inspectFlowerLayout(job.params, compact);
  for (const { score } of [before, after]) expect(score).toMatchObject({ targetJudgments: 338, byproductJudgments: 0 });
  expect(after.expected[0]).toBeCloseTo(before.expected[0], 10);
  await act(async () => button('placement.start')!.click());
  const orange = getFlowerIconName(family, 'orange');
  const white = getFlowerIconName(family, 'white');
  expect(host.run.mock.calls[0][0].params).toMatchObject({
    mode: 'place', rows: 14, cols: 15, obstacles: Array(210).fill(false), reserve: { [orange]: 2 },
    cells: [...rows.join('')].map(c => c === '.' ? null : c === 'o' ? orange : white),
  });
});

it('restores a legacy garden across families and rejects a trial route for a different target', async () => {
  const garden: GardenSnapshot = {
    family: 'violet', rows: 2, cols: 2, boundaryMode: 'walled', targets: ['fuchsia'],
    cells: ['purple', null, 'pink', 'purple'], obstacles: [false, false, false, true],
  };
  const { values } = await openCustomGarden(garden);
  const inventory = values.get(FLOWER_INVENTORY_KEY);
  act(() => button('copy.load_layout')!.click());
  const saved = JSON.parse(values.get(FLOWER_PLAN_KEY)!).plan;
  expect(saved).toMatchObject({
    simFamily: 'violet', activeTargets: ['fuchsia'], spaceMode: 'custom', boundaryMode: 'walled',
    customRows: 3, customCols: 3, customObstacles: [false, false, false, false, true, false, false, false, false],
  });
  expect(button('reSolveBtn')).toBeDefined();
  expect(cell('A1').getAttribute('aria-label')).toContain(getFlowerDisplayName('violet', 'purple'));
  expect(cell('A2').getAttribute('aria-label')).toContain(getFlowerDisplayName('violet', 'pink'));
  expect(cell('B2').getAttribute('aria-label')).toContain(i18n.t('flowerWorkbench.obstacleBadge'));
  expect(values.get(FLOWER_INVENTORY_KEY)).toBe(inventory);

  const trial = TRIAL_RECIPES.find(r => r.family === 'violet' && r.result === 'black_velvet')!;
  const invalid = { ...garden, trialRoute: trial.id, cells: ['pink', null, 'purple', null] };
  const layout = dom.document.body.elements('textarea')[0];
  act(() => layout.input(JSON.stringify(invalid)));
  act(() => button('copy.load_manual_layout')!.click());
  expect(dom.document.body.textContent).toContain(
    i18n.t('flowerWorkbench.copy.invalid_plan_manual_layouts_require_3_32_rows_and_columns'));
  act(() => button('copy.export_layout')!.click());
  expect(JSON.parse(layout.value).cells).toEqual(['purple', null, null, 'pink', null, null, null, null, null]);
  expect(JSON.parse(values.get(FLOWER_PLAN_KEY)!).plan).toEqual(saved);
  expect(values.get(FLOWER_INVENTORY_KEY)).toBe(inventory);
});

it('blocks an unverified route, but allows a solved ordinary route with unsaved parent counts', async () => {
  const family = 'winter_adonis';
  const plan = { ...defaultFlowerPlan(), simFamily: family, activeTargets: ['frostwhite'] };
  const stock = { 'winter_adonis:white': 2, 'winter_adonis:sky_blue': 2, 'winter_adonis:cream': 2 };
  const values = new Map([[FLOWER_PLAN_KEY, JSON.stringify({ plan, showSimulator: true })],
    [FLOWER_INVENTORY_KEY, JSON.stringify(stock)]]);
  await openSimulator(values);
  const blocked = () => button('placement.start')!.matches(':disabled');
  expect(blocked()).toBe(false);
  const label = i18n.t('flowerWorkbench.parentCountLabel', { name: getColorName(family, 'white') });
  const count = dom.document.body.elements('input').find(el => el.getAttribute('aria-label') === label)!;
  act(() => count.input('3'));
  expect(blocked()).toBe(true);
  solve();
  expect(button('restoreInventory')).toBeDefined();
  expect(blocked()).toBe(false);

  const candidate = dom.document.body.elements('button')
    .find(el => el.textContent.endsWith(i18n.t('flowerWorkbench.trialOnly')))!;
  act(() => candidate.click());
  solve();
  // Only the candidate uses cream. Check that a planted layout has actually loaded.
  expect(dom.document.body.elements('button').some(el =>
    el.getAttribute('aria-label')?.includes(getFlowerDisplayName(family, 'cream')))).toBe(true);
  expect(blocked()).toBe(true);
  expect(button('placement.check')!.matches(':disabled')).toBe(false);
});

it('submits the visible grid with reserves and keeps a scan from starting during placement', async () => {
  host.run.mockImplementationOnce(({ signal }) => new Promise<void>(done => {
    signal.addEventListener('abort', () => done());
  }));
  panel();
  const scan = button('placement.check')!;
  act(() => { button('placement.start')!.click(); scan.click(); });
  expect(host.run).toHaveBeenCalledOnce();
  const { params, signal } = host.run.mock.calls[0][0];
  expect(params).toEqual({
    mode: 'place', rows: 3, cols: 3, track: true, resume: false, restart: false, reserve: { 奶黄冰凌花: 2 },
    cells: [null, null, '奶黄冰凌花', null, null, null, null, null, null],
    obstacles: [false, true, false, false, false, false, false, false, false],
  });
  expect(button('placement.check')).toBeUndefined();
  await act(async () => button('placement.stop')!.click());
  expect(signal.aborted).toBe(true);
  expect(button('placement.check')!.matches(':disabled')).toBe(false);
});

it.each(['dye', 'hidden', 'silent', 'notified'])('merges a delayed scan once into the latest inventory (%s)', async path => {
  const values = new Map([[FLOWER_INVENTORY_KEY, JSON.stringify({ 'winter_adonis:orange': 3 })]]);
  const setItem = vi.fn((key: string, value: string) => { values.set(key, value); });
  vi.stubGlobal('localStorage', { getItem: (key: string) => values.get(key) ?? null, setItem });
  let finish!: () => void;
  host.run.mockImplementationOnce(async ({ params, onSuccess }) => {
    await new Promise<void>(done => { finish = done; });
    host.invoke.mockResolvedValueOnce(JSON.stringify({
      id: params.scan_id, counts: { [getFlowerIconName('winter_adonis', 'orange')]: 8 },
    }));
    await onSuccess!();
  });
  const render = (open: boolean) => act(async () => {
    root.render(createElement(FlowerWorkbenchModal, { open, onClose: vi.fn(), variant: 'page' }));
  });
  await render(true);
  act(() => button('placement.check')!.click());
  const card = dom.document.body.elements('article').find(el => el.getAttribute('data-flower-card') === 'mauve')!;
  act(() => card.elements('button').find(el => el.getAttribute('data-flower-stock') !== null)!.click());
  const input = card.elements('input').find(el => el.getAttribute('data-flower-stock-input') !== null)!;
  act(() => { input.input('7'); input.dispatchEvent(new WorkbenchEvent('keydown', 'Enter')); });
  if (path === 'dye') act(() => button('dye.title')!.click());
  else await render(false);
  expect(button('placement.stop')).toBeUndefined();
  const changed = path === 'silent' || path === 'notified';
  const ownedKey = 'arrowpetit-flower-owned-v1';
  const note = { reserve: 2, planted: 0, picked: 0, reminder: 0, zero: true };
  if (changed) {
    values.set(FLOWER_INVENTORY_KEY, JSON.stringify({ 'moon_rose:mauve': 9 }));
    values.set(LEDGER_KEY, JSON.stringify({ 'winter_adonis:orange': note }));
    values.set(ownedKey, JSON.stringify(['moon_rose:mauve', 'winter_adonis:cream']));
    if (path === 'notified') act(() => {
      for (const key of [FLOWER_INVENTORY_KEY, LEDGER_KEY, ownedKey]) dispatchWorkbenchProgressReload(key);
    });
  }
  setItem.mockClear();
  await act(async () => finish());
  if (path !== 'dye') {
    expect(setItem).not.toHaveBeenCalled();
    await render(true);
    await render(false);
    await render(true);
  }
  expect(JSON.parse(values.get(FLOWER_INVENTORY_KEY)!)).toEqual({
    'winter_adonis:orange': 8, 'moon_rose:mauve': changed ? 9 : 7,
  });
  if (changed) {
    expect(JSON.parse(values.get(LEDGER_KEY)!)).toEqual({ 'winter_adonis:orange': { ...note, zero: false } });
    expect(JSON.parse(values.get(ownedKey)!)).toEqual(expect.arrayContaining([
      'moon_rose:mauve', 'winter_adonis:cream', 'winter_adonis:orange',
    ]));
  }
  act(() => button('tabRecipes')!.click());
  expect(host.invoke).toHaveBeenCalledWith('read_local_file', { filename: 'config/flower_scan.json' });
  expect(setItem.mock.calls.filter(([key]) => key === FLOWER_INVENTORY_KEY)).toHaveLength(1);
});

it.each(['stop', 'stale'])('ignores a scan that no longer belongs to the active task (%s)', async reason => {
  const setItem = vi.fn();
  vi.stubGlobal('localStorage', { getItem: () => null, setItem });
  let finish!: () => void;
  host.run.mockImplementationOnce(async ({ params, onSuccess }) => {
    await new Promise<void>(done => { finish = done; });
    host.invoke.mockResolvedValueOnce(JSON.stringify({
      id: reason === 'stale' ? 'old-id' : params.scan_id,
      counts: { [getFlowerIconName('winter_adonis', 'orange')]: 8 },
    }));
    if (reason === 'stale') await expect(onSuccess!()).rejects.toThrow(i18n.t('flowerWorkbench.placement.noResult'));
    else await onSuccess!();
  });
  await act(async () => root.render(createElement(FlowerWorkbenchModal, { open: true, onClose: vi.fn(), variant: 'page' })));
  act(() => button('placement.check')!.click());
  if (reason === 'stop') act(() => button('placement.stop')!.click());
  await act(async () => finish());
  expect(host.invoke).toHaveBeenCalledOnce();
  expect(setItem.mock.calls.some(([key]) => key === FLOWER_INVENTORY_KEY)).toBe(false);
});
