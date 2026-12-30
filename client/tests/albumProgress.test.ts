import * as React from 'react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import {
  commitAlbumSync,
  formatAlbumSyncMessage,
  planAlbumSync,
  resolveAlbumItemId,
  setDishProgressStorage,
  unmarkStale,
  type AlbumResults,
} from '@/utils/albumProgress';
import { askableMarks, takeMarks } from '@/utils/albumMarks';
import { creatures } from '@/utils/handbookCreatures';
import { CROP_CATALOG } from '@/utils/cropPlantingData';
import { CUISINE_RECIPES } from '@/utils/cuisineRecipes';
import { flowerTargets } from '@/utils/handbookFlowers';
import { flowerKey, getAllBaseFlowerKeys, getFlowerIconName } from '@/utils/flowerHybrid';
import {
  useSaveWorkbenchProgress,
  WORKBENCH_PROGRESS_RELOAD_EVENT,
} from '@/hooks/useSaveWorkbenchProgress';
import { setLanguage } from '@/i18n';
import { makeWorkbenchDom } from './stubs/workbenchDom';

class MemoryStorage implements Storage {
  private readonly store = new Map<string, string>();
  failOnKey: string | null = null;

  get length() {
    return this.store.size;
  }

  clear() {
    this.store.clear();
  }

  getItem(key: string) {
    return this.store.has(key) ? this.store.get(key)! : null;
  }

  key(index: number) {
    return [...this.store.keys()][index] ?? null;
  }

  removeItem(key: string) {
    this.store.delete(key);
  }

  setItem(key: string, value: string) {
    if (this.failOnKey === key) {
      throw new Error(`quota exceeded for ${key}`);
    }
    this.store.set(key, String(value));
  }
}

const sampleFish = creatures.filter((c) => c.kind === 'fish').slice(0, 2);
const sampleInsect = creatures.filter((c) => c.kind === 'insect').slice(0, 2);
const sampleShore = creatures.filter((c) => c.kind === 'shore').slice(0, 2);
const sampleCrop = CROP_CATALOG.flatMap((c) => c.fruits).slice(0, 2);
const sampleFlower = [...flowerTargets.values()].slice(0, 2);
const sampleDish = CUISINE_RECIPES.slice(0, 2);

const ACCOUNT = 'CN:100001';
/** A page read to its end. The total is as large as any list of the handbook. */
const page = (...names: string[]) => ({ count: names.length, total: 2000, names });
/** The plan of a scan that started with the marks there are now. */
const planNow = async (results: AlbumResults) => planAlbumSync(results, askableMarks(await takeMarks(), ACCOUNT));

let storage: MemoryStorage;
let events: string[];

beforeEach(() => {
  storage = new MemoryStorage();
  events = [];
  vi.stubGlobal('localStorage', storage);
  // 菜品收集实际写进料理记录（见 cuisineRecordStore.test.ts）；这里用同一个内存存储代替
  setDishProgressStorage({
    marks: async () => new Map([[ACCOUNT, storage.getItem('arrowpetit-cuisine-owned-v1')]]),
    getItem: (key) => storage.getItem(key),
    setItem: (key, value) => storage.setItem(key, value),
  });
  const win = Object.assign(new EventTarget(), {});
  win.addEventListener(WORKBENCH_PROGRESS_RELOAD_EVENT, (event) => {
    events.push((event as CustomEvent<string>).detail);
  });
  vi.stubGlobal('window', win);
});

afterEach(() => {
  vi.unstubAllGlobals();
});

describe('albumProgress', () => {
  it.each(['z香鱼', '香鱼A', 'ｚ香鱼'])('accepts a unique outside letter, but lists nothing to unmark on such a guess: %s', async (raw) => {
    storage.setItem('arrowpetit-creature-owned-v1', '["41052"]');
    const results = { fish: page(raw) };
    const plan = await planNow(results);
    expect(plan.changes[0]?.add).toEqual(['41024']);
    expect(plan.stale).toEqual([]);
    expect((await planNow({ fish: page('香鱼') })).stale).toMatchObject([{ group: 'creature', ids: ['41052'] }]);
    expect(results.fish.names).toEqual([raw]);
  });

  it.each(['zz香鱼', '香z鱼', 'z香鱼b', 'n鱼', 'x雏菊', '香鱼zz', 'z香渔'])('does not chain OCR guesses: %s', (raw) => {
    const plan = planAlbumSync({ fish: { count: 1, names: [raw] } });
    expect(plan.totalMatched).toBe(0);
  });

  it('does not silently choose between a stray prefix and a misread first character', () => {
    const plan = planAlbumSync({ star: { count: 1, names: ['n海胆'] } });
    expect(plan.totalMatched).toBe(0);
    expect(plan.summaries[0].suggestions[0].candidates).toEqual(expect.arrayContaining(['海胆', '绿海胆']));
  });

  it.each([
    { names: ['n海胆', '绿海胆'], remaining: ['海胆'] },
    { names: ['海胆', 'n海胆'], remaining: ['绿海胆'] },
    { names: ['n海胆', '海胆', '绿海胆'], remaining: [] },
  ])('excludes IDs already recognized anywhere on this tab: $names', ({ names, remaining }) => {
    const plan = planAlbumSync({ star: { count: names.length, names } });
    expect(plan.totalMatched).toBe(names.length - 1);
    expect(plan.summaries[0].suggestions.flatMap((row) => row.candidates)).toEqual(remaining);
  });

  it('adds to all four storage groups and lists the marks the game does not have', async () => {
    const existingCreature = creatures.find(
      (c) =>
        c.kind === 'fish' &&
        !sampleFish.some((s) => s.id === c.id),
    )!;
    storage.setItem('arrowpetit-creature-owned-v1', JSON.stringify([existingCreature.id]));
    storage.setItem('arrowpetit-crop-owned-v1', JSON.stringify([sampleCrop[1].id]));
    storage.setItem('arrowpetit-flower-owned-v1', JSON.stringify([]));

    const results: AlbumResults = {
      fish: page(sampleFish[0].names['zh-CN']),
      land: page(sampleInsect[0].names['zh-CN']),
      star: page(sampleShore[0].names['zh-CN']),
      crop: page(sampleCrop[0].name),
      flower: page(getFlowerIconName(sampleFlower[0].family, sampleFlower[0].color)),
      dishes: page(sampleDish[0].name),
    };

    setLanguage('zh-CN');
    const plan = await planNow(results);
    expect(plan.partial).toBe(false);
    expect(plan.stale).toEqual([
      { group: 'creature', ids: [existingCreature.id], names: [existingCreature.names['zh-CN']] },
      { group: 'crop', ids: [sampleCrop[1].id], names: [sampleCrop[1].name] },
    ]);
    expect(plan.totalUnmatched).toBe(0);
    expect(plan.totalMatched).toBe(6);

    const msg = await commitAlbumSync(plan);
    expect(msg).toBeTruthy();

    const savedCreatures = JSON.parse(storage.getItem('arrowpetit-creature-owned-v1')!);
    expect(savedCreatures).toContain(existingCreature.id);
    expect(savedCreatures).toContain(sampleFish[0].id);
    expect(savedCreatures).toContain(sampleInsect[0].id);
    expect(savedCreatures).toContain(sampleShore[0].id);

    const savedCrops = JSON.parse(storage.getItem('arrowpetit-crop-owned-v1')!);
    expect(savedCrops).toEqual([sampleCrop[1].id, sampleCrop[0].id]);
    expect(savedCrops.every((id: unknown) => typeof id === 'number')).toBe(true);

    const savedFlowers = JSON.parse(storage.getItem('arrowpetit-flower-owned-v1')!);
    expect(savedFlowers).toEqual([flowerKey(sampleFlower[0].family, sampleFlower[0].color)]);

    const savedDishes = JSON.parse(storage.getItem('arrowpetit-cuisine-owned-v1')!);
    expect(savedDishes).toEqual([sampleDish[0].id]);

    expect(events).toEqual([
      'arrowpetit-cuisine-owned-v1',
      'arrowpetit-creature-owned-v1',
      'arrowpetit-crop-owned-v1',
      'arrowpetit-flower-owned-v1',
    ]);
  });

  it('matches mixed scripts on all six tabs', async () => {
    storage.setItem('arrowpetit-flower-owned-v1', '[]');
    const results = {
      fish: { count: 2, names: ['银鯧', '黑珍珠鳉'] },
      land: { count: 2, names: ['紅星藍弄蝶', '酢浆灰蝶'] },
      star: { count: 1, names: ['普通黃道蟹'] },
      crop: { count: 1, names: ['小麥'] },
      flower: { count: 1, names: ['黃雏菊', '黄雛菊'] },
      dishes: { count: 1, names: ['海鮮大铺面', '海鮮大鋪麵'] },
    };
    const plan = planAlbumSync(results);
    expect(plan.totalMatched).toBe(8);
    expect(plan.totalUnmatched).toBe(0);
    expect(plan.changes.map((change) => change.add)).toEqual([
      ['41254', '41052', '44118', '44157', '43091'],
      [30215],
      ['daisy:yellow'],
      ['海鲜大铺面'],
    ]);
    await commitAlbumSync(plan);
    expect(planAlbumSync(results).changes).toEqual([]);
  });

  it('does not count a variant twice, match across tabs or guess an ambiguous color', () => {
    const results = {
      fish: { count: 2, names: ['銀鯧', '银鲳'] },
      land: { count: 1, names: ['銀鯧'] },
      flower: { count: 1, names: ['错雏菊'] },
    };
    const plan = planAlbumSync(results);
    expect(plan.totalMatched).toBe(1);
    expect(plan.totalUnmatched).toBe(2);
  });

  it('recovers fish OCR variants without guessing other short names', () => {
    const results = { fish: { count: 2, names: ['银鯧', '赤紅'] } };
    const plan = planAlbumSync(results);
    const ids = ['银鲳', '赤魟'].map((name) => creatures.find((c) => c.names['zh-CN'] === name)!.id);
    expect(plan.changes[0].add).toEqual(ids);
    expect(plan.totalUnmatched).toBe(0);
    const other = planAlbumSync({ land: results.fish, fish: { count: 1, names: ['银错'] } });
    expect(other.totalMatched).toBe(0);
    expect(other.totalUnmatched).toBe(3);
  });

  it('recovers OCR aliases, punctuation noise, and unique edit-distance-1 typos', () => {
    const bitterling = creatures.find((c) => c.names['zh-CN'] === '彩石鳑鲏');
    const rainbowMinnow = creatures.find((c) => c.names['zh-CN'] === '彩虹鱥');
    const longDish = CUISINE_RECIPES.find((r) => r.name.length >= 4)!;
    const oneCharTypo = longDish.name.slice(0, -1) + 'X';

    const results: AlbumResults = {
      fish: {
        count: (bitterling ? 1 : 0) + (rainbowMinnow ? 1 : 0),
        names: [
          ...(bitterling ? [' 彩石·螃皱 '] : []),
          ...(rainbowMinnow ? ['彩虹鱼'] : []),
        ],
      },
      dishes: {
        count: 1,
        names: [oneCharTypo],
      },
      flower: {
        count: 1,
        names: ['白马齿苋'],
      },
    };

    const plan = planAlbumSync(results);
    const fishSummary = plan.summaries.find((s) => s.tab === 'fish')!;
    const dishSummary = plan.summaries.find((s) => s.tab === 'dishes')!;
    const flowerSummary = plan.summaries.find((s) => s.tab === 'flower')!;

    expect(fishSummary.matched).toBe(fishSummary.expected);
    expect(dishSummary.matched).toBe(1);
    expect(flowerSummary.matched).toBe(1);
    expect(plan.totalUnmatched).toBe(0);
  });

  it('keeps matched items when some OCR names are unmatched', async () => {
    const results: AlbumResults = {
      dishes: {
        count: 2,
        names: [sampleDish[0].name, '完全不存在的菜名XYZ'],
      },
    };

    const plan = planAlbumSync(results);
    expect(plan.totalMatched).toBe(1);
    expect(plan.totalUnmatched).toBe(1);
    expect(plan.summaries[0].unmatched).toEqual(['完全不存在的菜名XYZ']);

    await commitAlbumSync(plan);
    expect(JSON.parse(storage.getItem('arrowpetit-cuisine-owned-v1')!)).toEqual([sampleDish[0].id]);
  });

  it('lists what a tab does not have only when all of it was read, and unmarks nothing else', async () => {
    const key = 'arrowpetit-cuisine-owned-v1';
    const [first, second] = sampleDish;
    storage.setItem(key, JSON.stringify([first.id, second.id]));
    for (const dishes of [
      { ...page(first.name), count: 2 },
      { ...page(first.name, first.name), count: 1 },
      page(first.name, '完全不存在的菜名XYZ'),
      page(first.name, ' '),
      page(`${CUISINE_RECIPES.find((recipe) => recipe.name.length >= 4)!.name.slice(0, -1)}X`), // a guess
      { ...page(first.name), picked: true as const },
    ]) expect((await planNow({ dishes })).stale).toEqual([]);

    setLanguage('zh-CN');
    const plan = await planNow({ dishes: page(first.name) });
    expect(plan.stale).toEqual([{ group: 'cuisine', ids: [second.id], names: [second.name] }]);
    await commitAlbumSync(plan);
    expect(JSON.parse(storage.getItem(key)!)).toEqual([first.id, second.id]);

    // Marked by hand in the meantime: that was not asked about.
    const third = CUISINE_RECIPES[2];
    storage.setItem(key, JSON.stringify([first.id, second.id, third.id]));
    await unmarkStale(plan.stale);
    expect(JSON.parse(storage.getItem(key)!)).toEqual([first.id, third.id]);
    expect(events).toEqual([key]);
    await unmarkStale(plan.stale);
    expect(events).toEqual([key]);
  });

  it('says nothing about the creature tabs that were not read', async () => {
    storage.setItem('arrowpetit-creature-owned-v1', JSON.stringify([sampleFish[0].id, sampleInsect[0].id]));
    const plan = await planNow({ fish: page(sampleFish[1].names['zh-CN']) });
    expect(plan.stale).toMatchObject([{ ids: [sampleFish[0].id] }]);
    expect(plan.changes[0].add).toEqual([sampleFish[1].id]);
  });

  it('migrates legacy flower/recipe IDs and tolerates corrupted localStorage', async () => {
    // Legacy flower key 'daisy:champagne' migrates to 'daisy:pastel_pink'
    // Legacy recipe ID '绵密麦奶' migrates to '绵绵麦奶'
    storage.setItem('arrowpetit-flower-owned-v1', JSON.stringify(['daisy:champagne']));
    storage.setItem('arrowpetit-cuisine-owned-v1', JSON.stringify(['绵密麦奶']));
    storage.setItem('arrowpetit-crop-owned-v1', '{corrupted-json');

    const pastelDaisy = [...flowerTargets.values()].find(
      (item) => item.family === 'daisy' && item.color === 'pastel_pink',
    )!;
    const migratedDish = CUISINE_RECIPES.find((r) => r.id === '绵绵麦奶')!;

    const plan = await planNow({
      flower: page(getFlowerIconName(pastelDaisy.family, pastelDaisy.color)),
      dishes: page(migratedDish.name),
      crop: page(sampleCrop[0].name),
    });

    // Migrated legacy IDs match scanned entries: nothing spurious to unmark.
    expect(plan.stale).toEqual([]);
    // Corrupted crop storage was tolerated and replaced cleanly
    await commitAlbumSync(plan);
    expect(JSON.parse(storage.getItem('arrowpetit-crop-owned-v1')!)).toEqual([sampleCrop[0].id]);
  });

  describe('saving the dishes with the host and the rest here', () => {
    const CROPS = 'arrowpetit-crop-owned-v1';
    const FLOWERS = 'arrowpetit-flower-owned-v1';
    const DISHES = 'arrowpetit-cuisine-owned-v1';
    const crops = CROP_CATALOG.flatMap((c) => c.fruits).slice(0, 4);
    const [daisy] = sampleFlower;
    const results: AlbumResults = {
      crop: { count: 1, names: [crops[0].name] },
      flower: { count: 1, names: [getFlowerIconName(daisy.family, daisy.color)] },
      dishes: { count: 1, names: [sampleDish[0].name] },
    };
    const saved = (key: string) => JSON.parse(storage.getItem(key) ?? 'null');

    /** The host takes its time over the dishes; the test says how it ends. */
    function slowHost() {
      const host = { save: () => {}, refuse: (_error: Error) => {} };
      setDishProgressStorage({
        getItem: (key) => storage.getItem(key),
        setItem: (key, value) => new Promise<void>((resolve, reject) => {
          host.save = () => { storage.setItem(key, value); resolve(); };
          host.refuse = reject;
        }),
      });
      return host;
    }

    beforeEach(() => {
      storage.setItem(CROPS, JSON.stringify([crops[1].id, crops[2].id]));
      storage.setItem(FLOWERS, '[]');
    });

    it.each(['save', 'refuse'] as const)('keeps what another page changes meanwhile, when the host is to %s them', async (end) => {
      const host = slowHost();
      const saving = commitAlbumSync(planAlbumSync(results));
      expect(saved(CROPS)).toEqual([crops[1].id, crops[2].id]); // nothing before the host has answered
      storage.setItem(CROPS, JSON.stringify([crops[1].id, crops[3].id])); // one unmarked, one marked
      if (end === 'save') {
        host.save();
        await saving;
        expect(saved(CROPS)).toEqual([crops[1].id, crops[3].id, crops[0].id]);
        expect(saved(FLOWERS)).toEqual([flowerKey(daisy.family, daisy.color)]);
      } else {
        host.refuse(new Error('disk full'));
        await expect(saving).rejects.toThrow('disk full');
        expect(saved(CROPS)).toEqual([crops[1].id, crops[3].id]);
        expect(saved(FLOWERS)).toEqual([]);
        expect(events).toEqual([]);
      }
    });

    it('unmarks in what is stored by then, too', async () => {
      const host = slowHost();
      storage.setItem(DISHES, JSON.stringify([sampleDish[0].id, sampleDish[1].id]));
      const saving = unmarkStale([
        { group: 'crop', ids: [crops[1].id], names: [] }, { group: 'cuisine', ids: [sampleDish[1].id], names: [] },
      ]);
      storage.setItem(CROPS, JSON.stringify([crops[1].id, crops[2].id, crops[3].id]));
      host.save();
      await saving;
      expect([saved(DISHES), saved(CROPS)]).toEqual([[sampleDish[0].id], [crops[2].id, crops[3].id]]);
    });

    it('writes nothing here when the host cannot save the dishes', async () => {
      const write = vi.spyOn(storage, 'setItem');
      setDishProgressStorage({ getItem: () => null, setItem: async () => { throw new Error('disk full'); } });
      await expect(commitAlbumSync(planAlbumSync(results))).rejects.toThrow('disk full');
      expect(write).not.toHaveBeenCalled();
      expect(events).toEqual([]);
    });

    it('puts back what it wrote here when there is no room for the rest, says that the dishes are saved, and adds the rest later', async () => {
      setLanguage('zh-CN');
      storage.failOnKey = FLOWERS;
      await expect(commitAlbumSync(planAlbumSync(results))).rejects.toThrow(/菜品收集已经存好.*quota exceeded/);
      expect([saved(CROPS), saved(FLOWERS)]).toEqual([[crops[1].id, crops[2].id], []]);
      expect(saved(DISHES)).toEqual([sampleDish[0].id]);
      expect(events).toEqual([DISHES]);
      // Without dishes to save there is nothing to say of them.
      await expect(commitAlbumSync(planAlbumSync(results))).rejects.toThrow(/^quota exceeded/);

      storage.failOnKey = null;
      await commitAlbumSync(planAlbumSync(results));
      expect([saved(CROPS), saved(FLOWERS)]).toEqual([[crops[1].id, crops[2].id, crops[0].id], [flowerKey(daisy.family, daisy.color)]]);
      expect(events).toEqual([DISHES, CROPS, FLOWERS]);
    });
  });

  it('hot-reloads open useSaveWorkbenchProgress consumers without writing stale data back', async () => {
    const dom = makeWorkbenchDom();
    vi.stubGlobal('React', React);
    vi.stubGlobal('IS_REACT_ACT_ENVIRONMENT', true);
    vi.stubGlobal('document', dom.document);
    vi.stubGlobal('window', dom.document.defaultView);

    const setItemSpy = vi.spyOn(storage, 'setItem');
    const load = () => new Set<string>(JSON.parse(storage.getItem('arrowpetit-cuisine-owned-v1') ?? '[]'));

    let observed: string[] = [];
    function Harness() {
      const [owned, setOwned] = React.useState<Set<string>>(() => load());
      observed = [...owned];
      useSaveWorkbenchProgress(
        'arrowpetit-cuisine-owned-v1',
        owned,
        true,
        undefined,
        { load, apply: setOwned },
      );
      return null;
    }

    const container = dom.document.body.appendChild(dom.document.createElement('div'));
    const { createRoot } = await import('react-dom/client');
    const root = createRoot(container as unknown as HTMLElement);

    await React.act(async () => root.render(React.createElement(Harness)));
    expect(observed).toEqual([]);
    setItemSpy.mockClear();

    await React.act(async () => {
      await commitAlbumSync(planAlbumSync({ dishes: { count: 1, names: [sampleDish[0].name] } }));
    });

    expect(observed).toEqual([sampleDish[0].id]);
    // Only commitAlbumSync itself wrote localStorage; the hook did NOT trigger a redundant writeback.
    expect(setItemSpy).toHaveBeenCalledTimes(1);

    await React.act(async () => root.unmount());
  });

  it('takes the base flowers for marks only until the game says which there are', async () => {
    const key = 'arrowpetit-flower-owned-v1';
    const base = new Set(getAllBaseFlowerKeys());
    const hybrid = [...flowerTargets.values()].find((f) => !base.has(flowerKey(f.family, f.color)))!;
    const id = flowerKey(hybrid.family, hybrid.color);
    const name = getFlowerIconName(hybrid.family, hybrid.color);

    // Not all of it was read: the default base flowers stay.
    await commitAlbumSync(planAlbumSync({ flower: { ...page(name), count: 2 } }));
    const saved = JSON.parse(storage.getItem(key)!);
    expect(saved).toContain(id);
    expect(saved.length).toBeGreaterThan(base.size);

    // All of it was: nobody marked the default ones, so there is nothing to ask about.
    for (const [names, next] of [[[name], [id]], [[], []]] as const) {
      storage.removeItem(key);
      const plan = await planNow({ flower: page(...names) });
      expect(plan.stale).toEqual([]);
      await commitAlbumSync(plan);
      expect(JSON.parse(storage.getItem(key)!)).toEqual(next);
    }
  });

  it('matches simplified/variant creature aliases without a guess', () => {
    const plan = planAlbumSync(
      {
        fish: { count: 2, names: ['黑珍珠鳉', '黄金突额隆头鱼'] },
        land: { count: 1, names: ['酢浆灰蝶'] },
      },
    );
    expect(plan.totalMatched).toBe(3);
    expect(plan.totalUnmatched).toBe(0);
    expect(plan.totalShortfall).toBe(0);
  });

  it('surfaces blank OCR shortfalls and rejects null tab payloads', () => {
    const plan = planAlbumSync(
      {
        dishes: { count: 2, names: [sampleDish[0].name, '   '] },
      },
    );
    expect(plan.summaries[0].blankCount).toBe(1);
    expect(plan.totalShortfall).toBe(1);
    expect(formatAlbumSyncMessage(plan)).toMatch(/album\.savedWithUnmatched|1/);

    expect(() =>
      planAlbumSync({ dishes: null } as unknown as AlbumResults),
    ).toThrow();
  });

  it('folds newly added traditional variants, aliases folded curry name, and supports folded fuzzy typos', () => {
    const plan = planAlbumSync(
      {
        dishes: { count: 1, names: ['夢幻蒜蓉海鮮咖哩'] },
        land: { count: 1, names: ['酢浆灰X'] },
      },
    );
    expect(plan.totalMatched).toBe(2);
    expect(plan.totalUnmatched).toBe(0);
    expect(plan.changes.find((c) => c.group === 'cuisine')?.add).toContain('梦幻蒜蓉海鲜咖');
  });

  it('computes totalMissing per tab and resolves canonical alias IDs', () => {
    storage.setItem('arrowpetit-crop-owned-v1', JSON.stringify([sampleCrop[0].id]));
    const plan = planAlbumSync(
      {
        crop: { count: 1, names: [sampleCrop[0].name] },
        dishes: { count: 2, names: [sampleDish[0].name, '不存在菜名'] },
        flower: { count: 2, names: ['   ', '   '] },
      },
    );
    // dishes: max(1 unmatched, 1 shortfall) = 1; flower: max(0 unmatched, 2 shortfall) = 2 -> totalMissing = 3
    expect(plan.totalUnmatched).toBe(1);
    expect(plan.totalShortfall).toBe(3);
    expect(plan.totalMissing).toBe(3);
    expect(resolveAlbumItemId('flower', '白大花马齿苋')).toBe('portulaca:white');
    expect(resolveAlbumItemId('flower', '白马齿苋')).toBe('portulaca:white');
  });

  it('reloads useSaveWorkbenchProgress on cross-tab storage events', async () => {
    const dom = makeWorkbenchDom();
    vi.stubGlobal('React', React);
    vi.stubGlobal('IS_REACT_ACT_ENVIRONMENT', true);
    vi.stubGlobal('document', dom.document);
    vi.stubGlobal('window', dom.document.defaultView);

    const setItemSpy = vi.spyOn(storage, 'setItem');
    const load = () => new Set<string>(JSON.parse(storage.getItem('arrowpetit-cuisine-owned-v1') ?? '[]'));

    let observed: string[] = [];
    function Harness() {
      const [owned, setOwned] = React.useState<Set<string>>(() => load());
      observed = [...owned];
      useSaveWorkbenchProgress(
        'arrowpetit-cuisine-owned-v1',
        owned,
        true,
        undefined,
        { load, apply: setOwned },
      );
      return null;
    }

    const container = dom.document.body.appendChild(dom.document.createElement('div'));
    const { createRoot } = await import('react-dom/client');
    const root = createRoot(container as unknown as HTMLElement);

    await React.act(async () => root.render(React.createElement(Harness)));
    setItemSpy.mockClear();

    await React.act(async () => {
      storage.setItem('arrowpetit-cuisine-owned-v1', JSON.stringify([sampleDish[1].id]));
      setItemSpy.mockClear();
      const evt = new Event('storage');
      Object.defineProperty(evt, 'key', { value: 'arrowpetit-cuisine-owned-v1' });
      dom.document.defaultView!.dispatchEvent(evt);
    });

    expect(observed).toEqual([sampleDish[1].id]);
    expect(setItemSpy).not.toHaveBeenCalled();

    await React.act(async () => root.unmount());
  });
});
