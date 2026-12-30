import * as React from 'react';
import type { Root } from 'react-dom/client';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { setLanguage } from '@/i18n';
import { buildFurnitureGroups, furnitureCatalog } from '@/features/furniture/catalog';
import { craftProfit } from '@/utils/craftProfit';
import { furnitureCatalog as compatFurnitureCatalog } from '@/utils/furnitureCatalog';
import { DEFAULT_LIVING_FILTERS, filterLiving, livingWays, UNKNOWN_WAY } from '@/utils/livingCatalog';
import { EMPTY_NEIGHBOR_GIFT_FILTER } from '@/utils/neighborGifts';
import { groupWishes, wishMaterials, wishPrices } from '@/utils/wishlist';
import { makeWorkbenchDom, type WorkbenchElement } from './stubs/workbenchDom';

const toastMock = vi.hoisted(() => Object.assign(vi.fn(), { dismiss: vi.fn() }));
vi.mock('sonner', () => ({ toast: toastMock }));
vi.mock('@/components/handbook/HandbookItemIcon', () => ({ HandbookItemIcon: () => null }));
vi.mock('@/services/backpackService', () => ({
  fetchBackpack: async () => ({ selected_key: 'default', active_key: null, sections: {} }),
}));
vi.mock('@/services/hostClient', async (original) => ({
  ...(await original<typeof import('@/services/hostClient')>()),
  watchJournal: () => () => undefined,
}));

import { FurnitureWorkbenchModal } from '@/components/FurnitureWorkbenchModal';
import { LivingDetail } from '@/components/living/LivingDetail';

const CLOTHING_KEY = 'arrowpetit-clothing-owned-v1';

let dom: ReturnType<typeof makeWorkbenchDom>;
let root: Root;
let store: Map<string, string>;

beforeEach(async () => {
  setLanguage('zh-CN');
  toastMock.mockClear();
  dom = makeWorkbenchDom();
  store = new Map();
  vi.stubGlobal('localStorage', {
    getItem: (key: string) => store.get(key) ?? null,
    setItem: (key: string, value: string) => { store.set(key, value); },
    removeItem: (key: string) => { store.delete(key); },
  });
  vi.stubGlobal('IS_REACT_ACT_ENVIRONMENT', true);
  vi.stubGlobal('document', dom.document);
  vi.stubGlobal('window', dom.document.defaultView);
  const { createRoot } = await import('react-dom/client');
  root = createRoot(dom.document.body.appendChild(dom.document.createElement('div')) as unknown as HTMLElement);
});

afterEach(async () => {
  await React.act(async () => root.unmount());
  vi.unstubAllGlobals();
});

const render = (node: React.ReactNode) => React.act(async () => root.render(node));
const elements = () => dom.document.body.elements() as WorkbenchElement[];
const click = (element: WorkbenchElement) => React.act(async () => element.click());

describe('furniture module catalog, sources and crafting rules', () => {
  it('keeps catalog identity across the compatibility entry and builds groups in data order', () => {
    expect(compatFurnitureCatalog).toBe(furnitureCatalog);
    expect(furnitureCatalog.groups.map((group) => group.id)).toEqual([
      '基础家具', '功能', '硬装', '日用装饰', '绿植', '户外', '其他',
    ]);
    expect(buildFurnitureGroups({
      a: { name: 'A', group: '第一组' },
      b: { name: 'B' },
      c: { name: 'C', group: '第二组' },
      d: { name: 'D', group: '第一组' },
    })).toEqual([
      { id: '第一组', kinds: ['a', 'd'] },
      { id: '第二组', kinds: ['c'] },
    ]);
  });

  it('classifies item 1753 as unknown source and item 2519 with raw material key fallback', () => {
    const unknownItem = furnitureCatalog.byId.get('1753')!;
    expect(unknownItem.name).toBe('花香花箱2号');
    expect(livingWays(unknownItem)).toEqual([UNKNOWN_WAY]);
    expect(craftProfit(unknownItem)).toBeNull();

    const fallbackItem = furnitureCatalog.byId.get('2519')!;
    expect(fallbackItem.name).toBe('人和家顺红包塔');
    expect(Object.entries(fallbackItem.craft ?? {}).map(([key, count]) => [furnitureCatalog.materialName(key), count])).toEqual([
      ['新春红包封面', 3],
    ]);
    expect(craftProfit(fallbackItem)).toBeNull();
  });

  it('filters combined group, set and missing progress and aggregates furniture wishlist materials', () => {
    const setName = '灿烂星';
    const members = furnitureCatalog.sets.get(setName)!;
    const owned = new Set([String(members[0].id)]);

    const missingInSet = filterLiving(
      furnitureCatalog,
      { ...DEFAULT_LIVING_FILTERS, set: setName, progress: 'missing' },
      owned,
      'zh-CN',
      EMPTY_NEIGHBOR_GIFT_FILTER,
    );
    expect(missingInSet).toHaveLength(members.length - 1);
    expect(missingInSet.some((item) => item.id === members[0].id)).toBe(false);

    const chair = furnitureCatalog.items.find((item) => item.name === '灿烂月亮椅')!;
    const stool = furnitureCatalog.items.find((item) => item.name === '布艺小方凳')!;
    const groups = groupWishes(furnitureCatalog, {
      '2519': { count: 2 },
      [String(chair.id)]: { count: 3 },
      [String(stool.id)]: { count: 4 },
      '60270': { count: 5 }, // clothing item must not leak into furniture wishlist
    });
    expect(groups.craft.map((row) => row.id)).toContain('2519');
    expect(groups.glenn.map((row) => row.id)).toEqual([String(stool.id)]);
    expect(wishMaterials(furnitureCatalog, groups.craft)).toEqual([
      { name: '陨星矿石', count: 30 },
      { name: '新春红包封面', count: 6 },
    ]);
    expect(wishPrices('glenn', groups.glenn)).toEqual([{ currency: '碎钱', amount: stool.glenn! * 4 }]);
  });
});

describe('furniture workbench details, shop lookup and clothing isolation', () => {
  it('renders unknown source for 1753 and raw material key for 2519 without crashing', async () => {
    await render(React.createElement(LivingDetail, {
      catalog: furnitureCatalog,
      item: furnitureCatalog.byId.get('1753')!,
      owned: new Set<string>(),
      bag: undefined,
      onToggle: vi.fn(),
      onOpen: vi.fn(),
    }));
    expect(elements().some((el) => el.getAttribute('data-living-way') === UNKNOWN_WAY)).toBe(true);

    await render(React.createElement(LivingDetail, {
      catalog: furnitureCatalog,
      item: furnitureCatalog.byId.get('2519')!,
      owned: new Set<string>(),
      bag: undefined,
      onToggle: vi.fn(),
      onOpen: vi.fn(),
    }));
    expect(dom.document.body.textContent).toContain('新春红包封面 ×3');
  });

  it('isolates furniture collection marks and undo from clothing storage', async () => {
    store.set(CLOTHING_KEY, JSON.stringify(['60270']));
    const onSearchAggregator = vi.fn();
    await render(React.createElement(FurnitureWorkbenchModal, {
      open: true,
      variant: 'page',
      onClose: vi.fn(),
      onSearchAggregator,
    }));

    const firstCard = elements().find((el) => el.getAttribute('data-living-card') !== null)!;
    const itemId = firstCard.getAttribute('data-living-card')!;
    const collectBtn = firstCard.elements('button').find((el) => el.getAttribute('data-collect-icon') !== null)!;
    await click(collectBtn);
    expect(JSON.parse(store.get(furnitureCatalog.progressKey)!)).toEqual([itemId]);
    expect(JSON.parse(store.get(CLOTHING_KEY)!)).toEqual(['60270']);

    const undo = toastMock.mock.calls.at(-1)?.[1]?.action?.onClick as (() => void) | undefined;
    expect(undo).toBeTypeOf('function');
    await React.act(async () => undo!());
    expect(JSON.parse(store.get(furnitureCatalog.progressKey)!)).toEqual([]);
    expect(JSON.parse(store.get(CLOTHING_KEY)!)).toEqual(['60270']);
  });
});
