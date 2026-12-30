import { beforeEach, describe, expect, it, vi } from 'vitest';
import type { BagResults } from '@/utils/bagLiving';

const mocks = vi.hoisted(() => ({
  apiGet: vi.fn(),
  runWorkbenchTask: vi.fn(),
  fetchBackpack: vi.fn(),
  saveBackpackScan: vi.fn(),
  /** Reloads the counts, as a client is told to when another one saves. */
  saved: [] as (() => void)[],
  toast: { success: vi.fn(), error: vi.fn() },
}));
vi.mock('@/utils/backendApi', () => ({ apiGet: mocks.apiGet }));
vi.mock('@/utils/paths', () => ({ isTauri: () => false }));
vi.mock('../src/services/backpackService', () => ({ fetchBackpack: mocks.fetchBackpack, saveBackpackScan: mocks.saveBackpackScan }));
vi.mock('../src/services/hostClient', () => ({
  watchJournal: (event: string, refresh: () => void) => {
    if (event === 'cuisine-record-changed') mocks.saved.push(refresh);
    return () => undefined;
  },
}));
vi.mock('../src/services/workbenchTask', () => ({ runWorkbenchTask: mocks.runWorkbenchTask }));
vi.mock('sonner', () => ({ toast: mocks.toast }));
vi.mock('@/i18n', () => ({ default: { t: (key: string) => key } }));

import type { BackpackScans, BackpackSections, ScannedIngredients } from '@/services/backpackService';
import type { CuisineInventory } from '@/services/cuisineRecordService';
import { loadBagShelves, presetBagSection, startBagScan, stopBagScan, toggleBagSection, useBag } from '@/services/bagService';
import { WORKBENCH_PROGRESS_RELOAD_EVENT } from '@/hooks/useSaveWorkbenchProgress';
import { collectedIngredients, commitAlbumSync, loadLivingCatalogs, markCollected, planAlbumSync } from '@/utils/albumProgress';
import { bagEntry, bagShelves, collectedInBag, countBag, findInBag, type BagTabResult } from '@/utils/bagLiving';
import { clothingCatalog } from '@/utils/clothingCatalog';
import { knownTotal, possibleTotal } from '@/utils/cuisineInventory';
import { furnitureCatalog } from '@/utils/furnitureCatalog';
import { creatures } from '@/utils/handbookCreatures';
import { DEFAULT_LIVING_FILTERS, filterLiving, type LivingCatalog } from '@/utils/livingCatalog';
import { getMaterialByName } from '@/utils/materialPrices';
import { EMPTY_NEIGHBOR_GIFT_FILTER } from '@/utils/neighborGifts';

const idOf = (catalog: LivingCatalog, name: string) => String(catalog.items.find((item) => item.name === name)!.id);
const chair = idOf(furnitureCatalog, '灿烂月亮椅');
const stool = idOf(furnitureCatalog, '布艺小方凳');
const shoes = idOf(clothingCatalog, '小星苗玩偶鞋');
const FURNITURE = {
  cells: 5, unknown: 1,
  items: [
    { name: '布艺小方凳', count: 26 }, { name: '灿烂月亮椅', count: null }, { name: '布艺小方凳', count: 2 }, { name: '图鉴里没有的椅子', count: 1 },
  ],
};
const AT = '2026-12-22T07:00:00Z';
const BEFORE = '2026-12-01T07:00:00Z';
const saved = (scans: BackpackScans): BackpackSections => Object.fromEntries(
  Object.entries(scans).map(([key, scan]) => [key, { ...scan, source: 'scan', updated_at: AT }]));
const ACCOUNT = 'CN:500000001';
const view = (sections: BackpackSections, ingredients: CuisineInventory | null = null, active: string | null = ACCOUNT) =>
  ({ selected_key: ACCOUNT, active_key: active, sections, ingredients });
const NO_INGREDIENTS: ScannedIngredients = { items: {}, unresolved: [], gone: [], doubtful: [], full: false };
const CLOTHING = { cells: 1, unknown: 0, items: [{ name: '小星苗玩偶鞋1', count: 1 }] };

const owned = (group: string): string[] => JSON.parse(localStorage.getItem(`arrowpetit-${group}-owned-v1`) ?? '[]');

beforeEach(async () => {
  vi.clearAllMocks();
  const stored = new Map<string, string>();
  vi.stubGlobal('localStorage', {
    getItem: (key: string) => stored.get(key) ?? null,
    setItem: (key: string, value: string) => void stored.set(key, value),
    removeItem: (key: string) => void stored.delete(key),
  });
  vi.stubGlobal('window', new EventTarget());
  mocks.saveBackpackScan.mockImplementation(async (_account: string, scans: BackpackScans) => view(saved(scans)));
  useBag.setState({ busy: false, stopping: false, sections: ['furniture'], lines: [], shelves: {}, loadFailed: false });
  await loadLivingCatalogs(['furniture', 'clothing']);
});

describe('what a scan leaves', () => {
  it('counts by catalog id, adds up stacks, and counts names the catalog lacks as not recognised', () => {
    expect(countBag({ furniture: FURNITURE, clothing: CLOTHING })).toEqual({
      sections: {
        furniture: { unknown: 2, items: { [stool]: 28, [chair]: null } },
        clothing: { unknown: 0, items: { [shoes]: 1 } },
      },
      ingredients: NO_INGREDIENTS,
    });
  });

  it('knows no total when one of the stacks could not be read, whichever comes first', () => {
    for (const counts of [[null, 2], [2, null]]) {
      const items = counts.map((count) => ({ name: '布艺小方凳', count }));
      expect(countBag({ furniture: { cells: 2, unknown: 0, items } })?.sections.furniture?.items).toEqual({ [stool]: null });
    }
  });

  it('refuses a malformed report', () => {
    const items = [{ name: '布艺小方凳', count: 0 }];
    expect(countBag({ furniture: { cells: 1, unknown: 0, items } })).toBeNull();
    expect(countBag({ furniture: { cells: 1, unknown: -1, items: [] } })).toBeNull();
    expect(countBag({ creatures: { cells: 1, unknown: 0, items: [{ id: 41001, name: '三色锦鲤', count: 1, stars: 4 }] } })).toBeNull();
    expect(countBag({ others: { cells: 1, unknown: 0, items: [{ id: -1, name: '新春红包', count: 1 }] } })).toBeNull();
    // A cell that is neither read nor counted as unknown would make everything else look gone.
    expect(countBag({ furniture: { cells: 1, unknown: 0, items: [] } })).toBeNull();
    expect(countBag({})).toBeNull();
    expect(countBag(null)).toBeNull();
  });

  it('shows an earlier count as old when a scan could not rule the item out', () => {
    const { furniture } = bagShelves({
      furniture: { items: { [chair]: null }, unknown: 3, source: 'scan', updated_at: AT, carried: { [stool]: 28 }, carried_at: BEFORE },
    });
    expect(bagEntry(furniture, chair)).toEqual({ count: null, at: Date.parse(AT), old: false });
    expect(bagEntry(furniture, stool)).toEqual({ count: 28, at: Date.parse(BEFORE), old: true });
    expect(bagEntry(furniture, 'x')).toBeNull();
    expect(bagEntry(undefined, chair)).toBeNull();
  });

  it('filters the handbook by what is in the backpack', () => {
    const filters = { ...DEFAULT_LIVING_FILTERS, progress: 'bag' as const };
    const names = (bag?: Record<string, number | null>) =>
      filterLiving(furnitureCatalog, filters, new Set(), 'zh-CN', EMPTY_NEIGHBOR_GIFT_FILTER, bag).map(({ name }) => name);
    expect(names({ [stool]: 28, [chair]: null }).sort()).toEqual(['布艺小方凳', '灿烂月亮椅']);
    expect(names()).toEqual([]);
  });
});

describe('ingredients in a scan', () => {
  const [koi, sunfish, strawberry, mushroom] = ['三色锦鲤', '太阳鱼', '草莓', '香菇'].map((name) => getMaterialByName(name)!);
  const cell = (item: { id: number; name: string }, count: number | null, stars?: number) =>
    ({ id: item.id, name: item.name, count, ...(stars === undefined ? {} : { stars }) });
  const tab = (items: BagTabResult['items'], unknown = 0): BagTabResult => ({ cells: items.length + unknown, unknown, items });

  it('go to the inventory by star level, the rest to its tab', () => {
    const firefly = { id: 44062, name: '萤火虫' };
    const found = countBag({
      creatures: tab([cell(koi, 4, 3), cell(koi, 99, 1), cell(koi, 12, 1), cell(firefly, 2, 1), cell(firefly, 1, 2)]),
    })!;
    expect(found.sections).toEqual({ creatures: { unknown: 0, items: { 44062: 3 } } });
    expect(found.ingredients.items).toEqual({ [koi.id]: [111, 0, 4] });
    // The whole tab was read: a fish that is not there is used up. Nothing is said about plants.
    expect(found.ingredients.gone).toContain(String(sunfish.id));
    expect(found.ingredients.gone).not.toContain(String(koi.id));
    expect(found.ingredients.gone).not.toContain(String(strawberry.id));
    expect([found.ingredients.doubtful, found.ingredients.full]).toEqual([[], false]);
  });

  it('is in doubt while something on its tab is in no list, for that can be any of them', () => {
    // Review of #1606: in a game in 繁體中文 the card of 罗非鱼 says 吳郭魚, which no list has.
    const others = tab([{ name: '有名温泉券', count: 1 }, { id: 201016, name: '塔法草地', count: 3 }]);
    const creatures = tab([cell(koi, 4, 3), { id: null, name: '吴郭鱼', count: 2, stars: 1 }]);
    const planting = tab([cell(strawberry, 32), { name: '新出的蘑菇', count: 1 }], 1);
    const found = countBag({ others, creatures, planting })!;
    expect(found.sections).toEqual({
      others: { unknown: 0, items: { 201016: 3 } }, creatures: { unknown: 1, items: {} }, planting: { unknown: 2, items: {} },
    });
    expect(found.ingredients).toMatchObject({ items: { [koi.id]: [0, 0, 4], [strawberry.id]: [32] }, gone: [], full: false });
    expect(found.ingredients.doubtful).toEqual(expect.arrayContaining([koi, sunfish, strawberry, mushroom].map(({ id }) => String(id))));
  });

  it('are one stock when two tabs show them', () => {
    const found = countBag({ consumables: tab([cell(strawberry, 32)]), planting: tab([cell(strawberry, 32), cell(mushroom, 18)]) })!;
    expect(found.ingredients.items).toEqual({ [strawberry.id]: [32], [mushroom.id]: [18] });
    // Not read on one tab, but on the other.
    const other = countBag({ consumables: tab([cell(strawberry, 32)]), planting: tab([cell(strawberry, null)]) })!;
    expect(other.ingredients).toMatchObject({ items: { [strawberry.id]: [32] }, unresolved: [] });
  });

  it('are unread rather than gone or zero when a number, a star or a cell is not certain', () => {
    const found = countBag({ creatures: tab([cell(koi, 5, 1), cell(koi, null, 2), cell(sunfish, 7, 0)], 1), planting: tab([]) })!;
    expect(found.ingredients.items).toEqual({ [koi.id]: [5, 0, 0] });
    expect(found.ingredients.unresolved).toEqual([
      { material: String(koi.id), rank: koi.quality, stars: 2, count: null },
      { material: String(sunfish.id), rank: sunfish.quality, stars: 0, count: 7 },
    ]);
    expect(found.ingredients.gone).toContain(String(strawberry.id));
    expect(found.ingredients.gone.some((id) => id.startsWith('41'))).toBe(false);
    // Any fish may be the cell that was not recognized, those that were seen included; plants may not.
    expect(found.ingredients.doubtful).toEqual(expect.arrayContaining([koi, sunfish].map(({ id }) => String(id))));
    expect(found.ingredients.doubtful).not.toContain(String(strawberry.id));
    expect(found.ingredients.full).toBe(false);
  });

  it('are complete when both tabs that hold them were read without a doubt', () => {
    expect(countBag({ creatures: tab([]), planting: tab([]) })!.ingredients.full).toBe(true);
    expect(countBag({ creatures: tab([]), consumables: tab([]) })!.ingredients.full).toBe(false);
  });

  it('are found in the backpack like everything else', () => {
    const shelves = bagShelves(
      { creatures: { items: { 44062: 3 }, unknown: 0, source: 'scan', updated_at: AT } },
      {
        items: { [koi.id]: [111, 0, 4], [mushroom.id]: [0] }, source: 'scan', updated_at: AT, coverage: 'partial',
        unresolved: [{ rank: 1, stars: 1, count: null, material: String(sunfish.id) }],
        carried: { [strawberry.id]: [32] }, carried_at: BEFORE,
      },
    );
    expect(findInBag(shelves, '44062')).toEqual({ count: 3, at: Date.parse(AT), old: false });
    expect(findInBag(shelves, String(koi.id))?.count).toBe(115);
    expect(findInBag(shelves, String(sunfish.id))?.count).toBeNull();
    expect(findInBag(shelves, String(strawberry.id))).toEqual({ count: 32, at: Date.parse(BEFORE), old: true });
    expect(findInBag(shelves, String(mushroom.id))).toBeNull();
  });

  it('are no known stock when an unread cell on their tab may be them', () => {
    // What is stored after a creature tab with one cell not recognized: nine sunfish from before.
    const inventory: CuisineInventory = {
      items: { [koi.id]: [1, 0, 0], [strawberry.id]: [32] }, source: 'scan', updated_at: AT, coverage: 'partial',
      carried: { [sunfish.id]: [9, 0, 0] }, carried_at: BEFORE,
    };
    expect(findInBag(bagShelves({}, inventory), String(sunfish.id))).toEqual({ count: 9, at: Date.parse(BEFORE), old: true });
    expect([knownTotal(inventory, String(sunfish.id)), possibleTotal(inventory, String(sunfish.id))]).toEqual([0, Infinity]);
    expect(knownTotal(inventory, String(strawberry.id))).toBe(32);
  });

  it('and the same item on two tabs has the latest number', () => {
    const section = (count: number, updated_at: string) => ({ items: { 50000: count }, unknown: 0, source: 'scan' as const, updated_at });
    expect(findInBag(bagShelves({ consumables: section(1, AT), planting: section(2, BEFORE) }), '50000')?.count).toBe(1);
  });

  it('knows every creature by the id its card uses', () => {
    expect(creatures.every(({ id }) => /^\d+$/.test(id))).toBe(true);
    expect(creatures.find(({ names }) => names['zh-CN'] === koi.name)?.id).toBe(String(koi.id));
  });
});

describe('what is in the backpack', () => {
  const creature = (name: string) => creatures.find(({ names }) => names['zh-CN'] === name)!.id;
  const koi = getMaterialByName('三色锦鲤')!;

  it('is collected, with or without a number, ingredients among the creatures too', () => {
    const items = [{ id: koi.id, name: koi.name, count: null, stars: 1 }, { id: Number(creature('机械虾')), name: '机械虾', count: 1, stars: 0 }];
    const found = Object.fromEntries(collectedInBag(countBag({ creatures: { cells: 2, unknown: 0, items }, furniture: FURNITURE, clothing: CLOTHING })!));
    expect(new Set(found.creature)).toEqual(new Set([String(koi.id), creature('机械虾')]));
    expect(new Set(found.furniture)).toEqual(new Set([chair, stool]));
    expect(found.clothing).toEqual([shoes]);
  });

  it('is added to the marks there are, once, and only what the handbook has', () => {
    const reloads = vi.fn();
    window.addEventListener(WORKBENCH_PROGRESS_RELOAD_EVENT, reloads);
    localStorage.setItem('arrowpetit-furniture-owned-v1', JSON.stringify([stool]));
    expect(markCollected('furniture', [chair, stool, 'no such chair'])).toBe(1);
    expect(owned('furniture')).toEqual([stool, chair]);
    expect(markCollected('furniture', [chair])).toBe(0);
    expect(reloads).toHaveBeenCalledTimes(1);
    expect(owned('creature')).toEqual([]);
  });

  it('is no list of all creatures there are, by which the stove scan rules out the fish without a mark', async () => {
    markCollected('creature', [String(koi.id)]);
    markCollected('creature', [creature('机械虾')]);
    expect(owned('creature')).toEqual([String(koi.id), creature('机械虾')]);
    expect(collectedIngredients()).toEqual({ items: [], categories: [] });
    // The album says so for the fish, then for the shore.
    await commitAlbumSync(planAlbumSync({ fish: { count: 1, names: ['太阳鱼'] } }));
    expect(collectedIngredients().categories).toEqual([]);
    await commitAlbumSync(planAlbumSync({ fish: { count: 1, names: ['太阳鱼'] }, star: { count: 0, names: [] } }));
    expect(collectedIngredients()).toEqual({
      items: ['三色锦鲤', '太阳鱼', '机械虾'].map((name) => String(getMaterialByName(name)!.id)).sort(), categories: ['aquatic', 'coastal'],
    });
  });

  it.each([
    ['a name nobody knows', { count: 2, names: ['太阳鱼', '认不出的鱼'] }],
    ['one name fewer than its title says', { count: 2, names: ['太阳鱼'] }],
    ['a name that is only a guess', { count: 1, names: ['太阳鱼x'] }],
    ['names the player picked after the scan broke off', { count: 1, names: ['太阳鱼'], picked: true as const }],
  ])('stays none after a sync that has one of the two tabs with %s', async (_what, tab) => {
    const whole = { fish: { count: 1, names: ['太阳鱼'] }, star: { count: 1, names: ['机械虾'] } };
    markCollected('creature', [String(koi.id)]);
    const star = { ...tab, names: tab.names.map((name) => name.replace('太阳鱼', '机械虾')) };
    for (const results of [{ ...whole, fish: tab }, { ...whole, star }]) {
      await commitAlbumSync(planAlbumSync(results));
      expect(owned('creature')).toContain(creature('太阳鱼'));
      expect(collectedIngredients().categories).toEqual([]);
    }
    await commitAlbumSync(planAlbumSync(whole));
    expect(collectedIngredients().categories).toEqual(['aquatic', 'coastal']);
  });

  it('is no such list either when the saved one could not be read', () => {
    localStorage.setItem('arrowpetit-creature-owned-v1', '{bad');
    markCollected('creature', [String(koi.id)]);
    expect(collectedIngredients()).toEqual({ items: [], categories: [] });
  });

  it('is added to a list the player has started, which goes on counting', () => {
    const sunfish = getMaterialByName('太阳鱼')!;
    localStorage.setItem('arrowpetit-creature-owned-v1', JSON.stringify([String(sunfish.id)]));
    markCollected('creature', [String(koi.id)]);
    expect(collectedIngredients()).toEqual({ items: [koi, sunfish].map(({ id }) => String(id)).sort(), categories: ['aquatic', 'coastal'] });
  });
});

describe('the stored counts', () => {
  const chairs = (count: number) => view(saved({ furniture: { items: { [chair]: count }, unknown: 0 } }));
  const shown = () => useBag.getState().shelves.furniture?.counts[chair];

  it('are read again when another client saves, watching only once', async () => {
    mocks.fetchBackpack.mockResolvedValueOnce(chairs(1)).mockResolvedValueOnce(chairs(2));
    await loadBagShelves();
    expect(shown()).toBe(1);
    expect(mocks.saved).toHaveLength(1);
    mocks.saved[0]();
    await vi.waitFor(() => expect(shown()).toBe(2));
    expect(mocks.saved).toHaveLength(1);
  });

  it('are the latest read, whichever answers first', async () => {
    let answer!: (value: unknown) => void;
    mocks.fetchBackpack.mockReturnValueOnce(new Promise((resolve) => { answer = resolve; })).mockResolvedValueOnce(chairs(2));
    const early = loadBagShelves();
    await loadBagShelves();
    answer(chairs(1));
    await early;
    expect(shown()).toBe(2);
  });

  it('stay on the page when a later read fails, with a word about it', async () => {
    mocks.fetchBackpack.mockResolvedValueOnce(chairs(1)).mockRejectedValueOnce(new Error('broken')).mockResolvedValueOnce(chairs(3));
    await loadBagShelves();
    await loadBagShelves();
    expect([shown(), useBag.getState().loadFailed]).toEqual([1, true]);
    await loadBagShelves();
    expect([shown(), useBag.getState().loadFailed]).toEqual([3, false]);
  });
});

describe('running a scan', () => {
  type Run = {
    entry: string; params: { session: string; tabs: string[] }; signal: AbortSignal; poll: () => Promise<void>;
    onSuccess: () => Promise<void>; failureDetail: () => Promise<string>; onError: (message: string, aborted: boolean) => void;
  };
  const report = (status: string, results: BagResults, line = 'last line') => mocks.apiGet.mockResolvedValue({ status, lines: ['first', line], account: ACCOUNT, results });

  it('scans the chosen sections and stores what was found', async () => {
    report('succeeded', { furniture: FURNITURE, clothing: CLOTHING });
    mocks.runWorkbenchTask.mockImplementation(async (run: Run) => {
      expect(useBag.getState().busy).toBe(true);
      await run.poll();
      expect(useBag.getState().lines).toEqual(['first', 'last line']);
      await run.onSuccess();
    });
    toggleBagSection('clothing');
    await startBagScan();
    const run = mocks.runWorkbenchTask.mock.calls[0][0] as Run;
    expect(run.entry).toBe('ArrowPetit_BagScanNext');
    expect(run.params.tabs).toEqual(['clothing', 'furniture']);
    expect(run.params.session).toMatch(/^[a-f0-9]{32}$/);
    expect(mocks.apiGet).toHaveBeenCalledWith(`/bag-scan?session=${run.params.session}`);
    const { sections: scans } = countBag({ furniture: FURNITURE, clothing: CLOTHING })!;
    expect(mocks.saveBackpackScan.mock.calls).toEqual([[ACCOUNT, scans, NO_INGREDIENTS]]);
    expect(useBag.getState()).toMatchObject({ busy: false, shelves: bagShelves(saved(scans)) });
    expect(useBag.getState().lines.slice(-2)).toEqual(['bag.collected', 'bag.saved']);
    expect(new Set(owned('furniture'))).toEqual(new Set([chair, stool]));
    expect(owned('clothing')).toEqual([shoes]);
  });

  it('keeps the section that was read when the next one fails, and says why it failed', async () => {
    report('failed', { furniture: FURNITURE }, 'why');
    mocks.runWorkbenchTask.mockImplementation(async (run: Run) => { throw new Error(await run.failureDetail()); });
    await startBagScan();
    const [account, scans] = mocks.saveBackpackScan.mock.calls[0];
    expect([account, Object.keys(scans)]).toEqual([ACCOUNT, ['furniture']]);
    expect(Object.keys(useBag.getState().shelves)).toEqual(['furniture']);
    expect(useBag.getState().lines.at(-1)).toBe('why');
    await vi.waitFor(() => expect(mocks.toast.error).toHaveBeenCalledWith('why'));
  });

  it('leaves the page to the account that is open now, when that is another one than was scanned', async () => {
    const now = saved({ furniture: { items: { [chair]: 1 }, unknown: 0 } });
    mocks.saveBackpackScan.mockImplementation(async (_account: string, scans: BackpackScans) => view(saved(scans), null, 'CN:500000002'));
    mocks.fetchBackpack.mockResolvedValue({ ...view(now, null, 'CN:500000002'), selected_key: 'CN:500000002' });
    report('succeeded', { furniture: FURNITURE });
    mocks.runWorkbenchTask.mockImplementation((run: Run) => run.onSuccess());
    await startBagScan();
    expect(mocks.saveBackpackScan.mock.calls[0][0]).toBe(ACCOUNT);
    expect(useBag.getState().lines).toContain('bag.otherAccount');
    expect(useBag.getState().lines).not.toContain('bag.collected');
    expect(owned('furniture')).toEqual([]);
    await vi.waitFor(() => expect(useBag.getState().shelves).toEqual(bagShelves(now)));
  });

  it('stores nothing when it is not said whose backpack was scanned', async () => {
    mocks.apiGet.mockResolvedValue({ status: 'succeeded', lines: ['x'], account: null, results: { furniture: FURNITURE } });
    mocks.runWorkbenchTask.mockImplementation((run: Run) => run.onSuccess());
    await startBagScan();
    expect(mocks.saveBackpackScan).not.toHaveBeenCalled();
    expect(useBag.getState().lines.at(-1)).toBe('bag.invalid');
  });

  it('stores nothing when stopped or when the report is malformed', async () => {
    report('succeeded', { furniture: { ...FURNITURE, cells: 1.5 } });
    mocks.runWorkbenchTask.mockImplementation((run: Run) => run.onSuccess());
    await startBagScan();
    expect(useBag.getState().lines.at(-1)).toBe('bag.invalid');

    report('succeeded', {});
    await startBagScan();
    expect(useBag.getState().lines.at(-1)).toBe('bag.failed');
    expect(mocks.toast.success).not.toHaveBeenCalled();

    report('stopped', { furniture: FURNITURE });
    mocks.runWorkbenchTask.mockImplementation(async (run: Run) => {
      stopBagScan();
      expect(run.signal.aborted && useBag.getState().stopping).toBe(true);
      await run.failureDetail();
      run.onError('x', true);
    });
    await startBagScan();
    expect(useBag.getState()).toMatchObject({ busy: false, stopping: false });
    expect(useBag.getState().lines.at(-1)).toBe('bag.stopped');
    expect(mocks.saveBackpackScan).not.toHaveBeenCalled();
    expect(owned('furniture')).toEqual([]);
  });

  it('says so when the counts cannot be saved, and keeps showing the old ones', async () => {
    const shelves = bagShelves(saved({ furniture: { items: { [chair]: 1 }, unknown: 0 } }));
    useBag.setState({ shelves });
    report('succeeded', { furniture: FURNITURE });
    mocks.saveBackpackScan.mockRejectedValue(new Error('disk'));
    mocks.runWorkbenchTask.mockImplementation((run: Run) => run.onSuccess());
    await startBagScan();
    expect(useBag.getState()).toMatchObject({ busy: false, shelves });
    expect(useBag.getState().lines.at(-1)).toBe('bag.saveFailed');
  });

  it('always keeps one section and starts from the one of the page', () => {
    toggleBagSection('furniture');
    expect(useBag.getState().sections).toEqual(['furniture']);
    presetBagSection('clothing');
    toggleBagSection('furniture');
    toggleBagSection('creatures');
    expect(useBag.getState().sections).toEqual(['creatures', 'clothing', 'furniture']);
  });
});
