/**
 * What 「同步万象收藏」 may ask to unmark, from the report of a scan to what is stored: the real service, rules and
 * record store, with the host's records and the scan itself played by the test.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type { CuisineRecord, CuisineRecordPatch, CuisineRecordView } from '@/services/cuisineRecordService';

const host = vi.hoisted(() => ({
  records: new Map<string, CuisineRecord>(),
  /** The game account the host treats as current: it learns of a change late. */
  active: 'CN:500000001',
  offline: false,
  writes: [] as (string | null)[],
}));
const mocks = vi.hoisted(() => ({
  apiGet: vi.fn(),
  runWorkbenchTask: vi.fn(),
  toast: { success: vi.fn(), error: vi.fn(), warning: vi.fn() },
}));
vi.mock('sonner', () => ({ toast: mocks.toast }));
vi.mock('@/utils/backendApi', () => ({ apiGet: mocks.apiGet }));
vi.mock('@/utils/paths', () => ({ isTauri: () => false }));
vi.mock('../src/services/workbenchTask', () => ({ runWorkbenchTask: mocks.runWorkbenchTask }));
vi.mock('@/services/hostClient', () => ({ watchJournal: () => () => undefined }));
vi.mock('@/services/cuisineRecordService', async () => {
  const { applyPatch } = await import('@/stores/cuisineRecordStore');
  const empty = (): CuisineRecord => ({ schema_version: 1, cooking_level: null, recipes: {}, inventory: null, updated_at: null });
  const view = (key: string): CuisineRecordView => ({
    selected_key: key,
    active_key: host.active,
    accounts: [...new Set([host.active, ...[...host.records.keys()].sort(), key])]
      .map((account) => ({ key: account, uid: account.slice(3), is_active: account === host.active })),
    record: host.records.get(key) ?? empty(),
  });
  const reachable = () => { if (host.offline) throw new Error('offline'); };
  return {
    fetchCuisineRecord: async (key: string | null) => { reachable(); return view(key ?? host.active); },
    updateCuisineRecord: async (key: string | null, patch: CuisineRecordPatch) => {
      reachable();
      const account = key ?? host.active;
      host.writes.push(account);
      const { record } = applyPatch(view(account), patch);
      host.records.set(account, patch.collected ? { ...record, collected: { ...patch.collected, updated_at: null } } : record);
      return view(account);
    },
  };
});

import i18n, { setLanguage } from '@/i18n';
import { useCuisineRecordStore } from '@/stores/cuisineRecordStore';
import {
  accountName, applyAlbumChoices, confirmAccount, confirmStale, declineAccount, keepStale, retryAlbum, startAlbum, useAlbum, type AlbumSyncReport,
} from '@/services/albumService';
import { CLOTHING_TABS, FURNITURE_TABS, resolveAlbumItemId, type AlbumResults } from '@/utils/albumProgress';
import { clothingCatalog } from '@/utils/clothingCatalog';
import { CUISINE_RECIPES } from '@/utils/cuisineRecipes';
import { getAllBaseFlowerKeys } from '@/utils/flowerHybrid';
import { furnitureCatalog } from '@/utils/furnitureCatalog';
import { creatures } from '@/utils/handbookCreatures';
import type { LivingCatalog } from '@/utils/livingCatalog';
import { getMaterialByName } from '@/utils/materialPrices';

const ME = 'CN:500000001';
const OTHER = 'CN:500000002';
const CREATURES = 'arrowpetit-creature-owned-v1';
const FLOWERS = 'arrowpetit-flower-owned-v1';
const [soup, stew, cake, salad] = CUISINE_RECIPES;
const [carp, eel, trout] = creatures.filter(({ kind }) => kind === 'fish');
const fishName = (fish: typeof carp) => fish.names['zh-CN'];
/** A page read to its end. The total is as large as any list of the handbook. */
const page = (...names: string[]) => ({ count: names.length, total: 2000, names });

const local = new Map<string, string>();
const marked = (key: string) => JSON.parse(local.get(key) ?? 'null');
const mark = (key: string, ids: readonly (string | number)[]) => local.set(key, JSON.stringify(ids));
const dishesOf = (account: string) => host.records.get(account)?.collected_recipes?.items;
const cook = (account: string, ...dishes: { id: string }[]) => host.records.set(account, {
  schema_version: 1, cooking_level: null, recipes: {}, inventory: null, updated_at: null,
  collected_recipes: { items: dishes.map(({ id }) => id), updated_at: null },
});
const idOf = (catalog: LivingCatalog, name: string) => String(catalog.items.find((item) => item.name === name)!.id);
const asked = () => useAlbum.getState().pendingStale?.stale.flatMap(({ names }) => names) ?? null;
/** The account the player is asked to save the dishes to */
const whose = () => useAlbum.getState().pendingAccount?.account ?? null;
const lines = () => useAlbum.getState().lines;

function report(results: AlbumResults, extra: object = {}): AlbumSyncReport {
  return { status: 'succeeded', lines: ['扫描完成'], account: ME, account_certain: true, other_accounts: false, results, ...extra } as AlbumSyncReport;
}

/** Start a sync whose scan reports ``result``; ``during`` happens while it runs. */
async function sync(result: AlbumSyncReport, during?: () => void): Promise<void> {
  mocks.apiGet.mockResolvedValue(result);
  mocks.runWorkbenchTask.mockImplementationOnce(async (task: {
    onStarted: () => void; onSuccess: () => Promise<void>; failureDetail: () => Promise<string>; onError: (message: string, aborted: boolean) => void;
  }) => {
    task.onStarted();
    during?.();
    if (result.status === 'succeeded') await task.onSuccess();
    else task.onError(await task.failureDetail(), false);
  });
  await startAlbum();
}

beforeEach(() => {
  setLanguage('zh-CN');
  vi.clearAllMocks();
  local.clear();
  vi.stubGlobal('localStorage', {
    getItem: (key: string) => local.get(key) ?? null,
    setItem: (key: string, value: string) => void local.set(key, value),
    removeItem: (key: string) => void local.delete(key),
  });
  vi.stubGlobal('window', { dispatchEvent: vi.fn() });
  host.records.clear();
  host.writes.length = 0;
  Object.assign(host, { active: ME, offline: false });
  useCuisineRecordStore.setState({ view: null, chosenKey: null, error: null, loading: false });
  useAlbum.setState({ busy: false, saving: false, sections: ['creature', 'plant', 'dishes'], lines: [], lastPlan: null, pendingAccount: null, pendingStale: null, review: null });
});

afterEach(() => {
  setLanguage('en-US');
  vi.unstubAllGlobals();
});

describe('whose album was scanned', () => {
  it('compares with, adds to and unmarks in the record of that account only', async () => {
    cook(ME, soup, stew);
    cook(OTHER, stew, cake);
    await sync(report({ dishes: page(stew.name, salad.name) }, { account: OTHER }));
    expect(dishesOf(OTHER)).toEqual([stew.id, cake.id, salad.id]);
    expect(asked()).toEqual([cake.name]);
    await confirmStale();
    expect(dishesOf(OTHER)).toEqual([stew.id, salad.id]);
    expect(dishesOf(ME)).toEqual([soup.id, stew.id]);
    expect(new Set(host.writes)).toEqual(new Set([OTHER]));
  });

  it('starts a record for an account that is new here with what was read, and asks nothing', async () => {
    cook(ME, soup, stew);
    await sync(report({ dishes: page(cake.name) }, { account: OTHER, other_accounts: true }));
    expect([dishesOf(OTHER), dishesOf(ME)]).toEqual([[cake.id], [soup.id, stew.id]]);
    expect(asked()).toBeNull();
  });

  it('answers for that account when another one is current by then', async () => {
    cook(ME, soup);
    cook(OTHER, cake);
    await sync(report({ dishes: page(soup.name, '神秘的某') })); // 神秘的菜 or 神秘的茶
    host.active = OTHER; // the player logged in with the other account, and the host learnt of it
    await applyAlbumChoices(useAlbum.getState().review!, new Map([[0, '神秘的茶']]));
    expect(dishesOf(ME)).toEqual([soup.id, '神秘的茶']);
    expect(dishesOf(OTHER)).toEqual([cake.id]);
    expect(asked()).toBeNull();
  });
});

/** No UID was read: the account is the one the client had when the scan started. */
const ASSUMED = { account_certain: false, other_accounts: true };

describe('dishes of an album that may be another account\'s', () => {
  it.each([
    ['an old report does not say whose it is', { account: undefined, account_certain: undefined, other_accounts: undefined }],
    ['the account was only assumed', ASSUMED],
    ['it looked like another account and was not read again', { ...ASSUMED, account: null }],
  ])('wait for the player when %s; what all accounts share is added at once', async (_why, extra) => {
    cook(ME, soup, stew);
    mark(CREATURES, [carp.id, eel.id]);
    await sync(report({ fish: page(fishName(carp), fishName(trout)), dishes: page(soup.name, cake.name) }, extra));
    expect(marked(CREATURES)).toEqual([carp.id, eel.id, trout.id]);
    expect([dishesOf(ME), host.writes]).toEqual([[soup.id, stew.id], []]);
    expect([whose(), asked()]).toEqual([ME, null]);
    // What was saved is not said to have the dishes, and with the panel closed a toast says that they wait.
    expect(lines().slice(1)).toEqual([i18n.t('album.partialSaved', { size: 1, matched: 2, added: 1 }), i18n.t('album.accountToast')]);
    await vi.waitFor(() => expect(mocks.toast.warning).toHaveBeenCalledWith(i18n.t('album.accountToast')));

    await confirmAccount();
    expect(dishesOf(ME)).toEqual([soup.id, stew.id, cake.id]);
    expect(host.records.get(ME)!.collected).toMatchObject({ categories: ['aquatic', 'coastal'] });
    expect([whose(), asked()]).toEqual([null, null]);
    expect(lines()[lines().length - 1]).toBe('菜品收集已存到 UID 500***001');
  });

  it('go nowhere when the player says no, and are asked about again by a replay', async () => {
    cook(ME, soup);
    await sync(report({ dishes: page(soup.name, cake.name) }, ASSUMED));
    declineAccount();
    expect([dishesOf(ME), host.writes, whose()]).toEqual([[soup.id], [], null]);
    await retryAlbum();
    expect([dishesOf(ME), host.writes, whose()]).toEqual([[soup.id], [], ME]);
    await confirmAccount();
    expect(dishesOf(ME)).toEqual([soup.id, cake.id]);
    await retryAlbum(); // there is nothing left to save
    expect(whose()).toBeNull();
  });

  it.each([['assumed', ASSUMED], ['not known at all', { ...ASSUMED, account: null }]])(
    'go to the account the player was asked about, though the client is on another one by then: %s', async (_whose, extra) => {
      cook(ME, soup);
      cook(OTHER, salad);
      await sync(report({ dishes: page(cake.name) }, extra));
      host.active = OTHER;
      await useCuisineRecordStore.getState().selectAccount(OTHER);
      expect(whose()).toBe(ME);
      await confirmAccount();
      expect([dishesOf(ME), dishesOf(OTHER)]).toEqual([[soup.id, cake.id], [salad.id]]);
      expect(new Set(host.writes)).toEqual(new Set([ME]));
    });

  it('are offered to the account that was current when the scan started, not to the one that is by now', async () => {
    cook(ME, soup);
    cook(OTHER, salad);
    await sync(report({ dishes: page(cake.name) }, ASSUMED), () => { host.active = OTHER; });
    expect(whose()).toBe(ME);
  });

  it('are offered to an account that was read without being certain only when the client knows it', async () => {
    cook(ME, soup);
    const misread = 'CN:500700001';
    expect(accountName(misread)).toBe(accountName(ME)); // the player could not tell
    await sync(report({ dishes: page(cake.name) }, { ...ASSUMED, account: misread }));
    expect(whose()).toBe(ME);
    declineAccount();
    cook(OTHER, salad);
    await sync(report({ dishes: page(cake.name) }, { ...ASSUMED, account: OTHER }));
    expect(whose()).toBe(OTHER);
    await confirmAccount();
    expect([dishesOf(ME), dishesOf(OTHER)]).toEqual([[soup.id], [salad.id, cake.id]]);
    expect(host.records.has(misread)).toBe(false);
  });

  it.each(['succeeded', 'failed'] as const)('are asked about once a scan: names picked later follow the answer (it %s)', async (status) => {
    cook(ME, soup);
    const unclear = '神秘的某'; // 神秘的菜 or 神秘的茶
    await sync(report({ dishes: page(unclear, unclear) }, { ...ASSUMED, status }));
    expect([dishesOf(ME), whose()]).toEqual([[soup.id], null]);
    await applyAlbumChoices(useAlbum.getState().review!, new Map([[0, '神秘的茶']]));
    expect([dishesOf(ME), whose()]).toEqual([[soup.id], ME]);
    await confirmAccount();
    host.active = OTHER;
    await applyAlbumChoices(useAlbum.getState().review!, new Map([[0, '神秘的菜']]));
    expect([dishesOf(ME), dishesOf(OTHER), whose()]).toEqual([[soup.id, '神秘的茶', '神秘的菜'], undefined, null]);
  });

  it('are what the question is for: without any, nothing is asked and nothing is written to an account', async () => {
    cook(ME, soup);
    await sync(report({ fish: page(fishName(carp)), dishes: page(soup.name) }, ASSUMED));
    expect(marked(CREATURES)).toEqual([carp.id]);
    expect([whose(), host.writes]).toEqual([null, []]);
  });
});

describe('a record that cannot be reached', () => {
  it('at the start leaves its dishes out of the question', async () => {
    cook(ME, soup, stew);
    mark(CREATURES, [carp.id, eel.id]);
    host.offline = true;
    await sync(report({ fish: page(fishName(carp)), dishes: page(soup.name) }), () => { host.offline = false; });
    expect(asked()).toEqual([fishName(eel)]);
  });

  it('when nobody can say which account to ask about saves nothing, and says why; a replay does all of it', async () => {
    cook(ME, soup);
    host.offline = true;
    await sync(report({ fish: page(fishName(carp)), dishes: page(cake.name) }, ASSUMED));
    expect([marked(CREATURES), whose()]).toEqual([null, null]);
    expect(lines()[lines().length - 1]).toBe(i18n.t('album.dishRecordUnavailable'));
    host.offline = false;
    await retryAlbum();
    expect([marked(CREATURES), whose()]).toEqual([[carp.id], ME]);
  });

  it('when the dishes are to be saved leaves the question open, and says why', async () => {
    cook(ME, soup);
    await sync(report({ dishes: page(cake.name) }, ASSUMED));
    host.offline = true;
    await confirmAccount();
    expect([dishesOf(ME), whose(), lines()[lines().length - 1]]).toEqual([[soup.id], ME, 'offline']);
    host.offline = false;
    await confirmAccount();
    expect([dishesOf(ME), whose()]).toEqual([[soup.id, cake.id], null]);
  });

  it('when the marks are to go leaves every one of them, and says why', async () => {
    cook(ME, soup, stew);
    mark(CREATURES, [carp.id, eel.id]);
    await sync(report({ fish: page(fishName(carp)), dishes: page(soup.name) }));
    host.offline = true;
    await confirmStale();
    expect(marked(CREATURES)).toEqual([carp.id, eel.id]);
    expect(dishesOf(ME)).toEqual([soup.id, stew.id]);
    expect(lines()[lines().length - 1]).toBe('offline');
  });
});

describe('marks that several accounts share', () => {
  it('are left alone when this computer knows more than one, and the log says so', async () => {
    cook(ME, soup, stew);
    mark(CREATURES, [carp.id, eel.id, trout.id]);
    await sync(report({ fish: page(fishName(carp)), dishes: page(soup.name) }, { other_accounts: true }));
    expect(asked()).toEqual([stew.name]);
    expect(lines().some((line) => line.includes('2 种') && line.includes('共用'))).toBe(true);
    await confirmStale();
    expect(marked(CREATURES)).toEqual([carp.id, eel.id, trout.id]);
    expect(dishesOf(ME)).toEqual([soup.id]);
  });
});

describe('what was marked when the scan started', () => {
  it('is all that can be asked about, however long an answer takes', async () => {
    cook(ME, soup, stew);
    mark(CREATURES, [carp.id, eel.id]);
    const misread = 'n海胆'; // 海胆 or 绿海胆
    await sync(report({ fish: page(fishName(carp)), star: page(misread), dishes: page(soup.name) }), () => {
      mark(CREATURES, [carp.id, eel.id, trout.id]);
      cook(ME, soup, stew, cake);
    });
    expect(asked()).toEqual([fishName(eel), stew.name]);
    await confirmStale();
    const shore = creatures.filter(({ kind }) => kind === 'shore');
    mark(CREATURES, [...marked(CREATURES), shore.find((item) => !fishName(item).includes('海胆'))!.id]);
    await applyAlbumChoices(useAlbum.getState().review!, new Map([[0, '海胆']]));
    expect(marked(CREATURES)).toHaveLength(4);
    expect(dishesOf(ME)).toEqual([soup.id, cake.id]);
    expect(asked()).toBeNull();
  });
});

describe('what the album cannot settle', () => {
  it('does not take the skin tones, which have no page, for not collected', async () => {
    const skins = clothingCatalog.items.filter(({ kind }) => kind === 'skin-tone').map(({ id }) => String(id));
    expect(skins).toHaveLength(7);
    const [shovel, rod] = ['缀绿铲子', '缀绿钓竿'].map((name) => idOf(clothingCatalog, name));
    mark(clothingCatalog.progressKey, [...skins, shovel, rod]);
    await sync(report({ ...Object.fromEntries(CLOTHING_TABS.map((tab) => [tab, page()])), 'clothing-tools': page('缀绿铲子') }));
    expect(asked()).toEqual(['缀绿钓竿']);
    await confirmStale();
    expect(marked(clothingCatalog.progressKey)).toEqual([...skins, shovel]);
  });

  it('asks nothing about a page with fewer things than the handbook lists for it', async () => {
    mark(CREATURES, [carp.id, eel.id]);
    const all = creatures.filter(({ kind }) => kind === 'fish').length;
    await sync(report({ fish: { ...page(fishName(carp)), total: all - 1 } }));
    expect(asked()).toBeNull();
    expect(lines().some((line) => line.includes(String(all)) && line.includes(String(all - 1)))).toBe(true);
    await sync(report({ fish: { ...page(fishName(carp)), total: all } }));
    expect(asked()).toEqual([fishName(eel)]);
  });

  it('does not ask again about what the player kept', async () => {
    cook(ME, soup, stew);
    cook(OTHER, stew);
    mark(CREATURES, [carp.id, eel.id]);
    const results = { fish: page(fishName(carp)), dishes: page(soup.name) };
    await sync(report(results));
    expect(asked()).toEqual([fishName(eel), stew.name]);
    keepStale();
    mark(CREATURES, [carp.id, eel.id, trout.id]);
    await sync(report(results));
    expect(asked()).toEqual([fishName(trout)]);
    // What was kept for one account says nothing about the dishes of another.
    await sync(report({ dishes: page(soup.name) }, { account: OTHER }));
    expect(asked()).toEqual([stew.name]);
  });
});

describe('names picked after a scan broke off', () => {
  it('do not stand for a page that was read: the default flowers stay and nothing is asked', async () => {
    await sync(report({ flower: { count: 1, total: 2000, names: ['某粉风铃草'] } }, { status: 'failed' }));
    await applyAlbumChoices(useAlbum.getState().review!, new Map([[0, '浅粉风铃草']]));
    expect(marked(FLOWERS)).toEqual([...getAllBaseFlowerKeys(), resolveAlbumItemId('flower', '浅粉风铃草')]);
    expect(asked()).toBeNull();
  });
});

describe('the stove', () => {
  it('is told what the game has on a page that was read, and that a page nobody read is as before', async () => {
    const [caught, missed] = creatures.filter((item) => item.kind === 'fish' && getMaterialByName(fishName(item)));
    mark(CREATURES, [caught.id, missed.id]);
    await sync(report({ fish: page(fishName(caught)) }));
    const told = () => host.records.get(ME)!.collected!;
    const { categories, items } = told();
    expect(items).toHaveLength(2);
    await confirmStale();
    expect(told()).toMatchObject({ categories, items: [String(getMaterialByName(fishName(caught))!.id)] });
  });
});

describe('the names', () => {
  it('follow the language of the client, in the question and in the log of what was unmarked', async () => {
    setLanguage('en-US');
    cook(ME, soup, stew);
    mark(CREATURES, [carp.id, eel.id]);
    mark('arrowpetit-crop-owned-v1', [30215]);
    mark(FLOWERS, ['daisy:white']);
    mark(furnitureCatalog.progressKey, [idOf(furnitureCatalog, '灿烂月亮椅')]);
    await sync(report({
      fish: page(fishName(carp)), crop: page(), flower: page(), dishes: page(soup.name),
      ...Object.fromEntries(FURNITURE_TABS.map((tab) => [tab, page()])),
    }));
    const names = asked()!;
    expect(names).toHaveLength(5);
    expect(names).toContain(eel.names.en);
    expect(names.join()).not.toMatch(/\p{Script=Han}/u);
    await confirmStale();
    const last = lines()[lines().length - 1];
    for (const name of names) expect(last).toContain(name);
  });

  it('stay in the log when names are picked after that', async () => {
    cook(ME, soup, stew);
    mark(CREATURES, [carp.id]);
    await sync(report({ star: page('n海胆'), dishes: page(soup.name) }));
    await confirmStale();
    const unmarked = lines()[lines().length - 1];
    expect(unmarked).toContain(stew.name);
    await applyAlbumChoices(useAlbum.getState().review!, new Map([[0, '海胆']]));
    expect(lines()).toContain(unmarked);
    expect(lines().filter((line) => line === '扫描完成')).toHaveLength(1);
  });
});
