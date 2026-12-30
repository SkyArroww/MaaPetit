import * as React from 'react';
import type { Root } from 'react-dom/client';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import i18n, { setLanguage } from '@/i18n';
import { CLOTHING_GROUPS, clothingCatalog } from '@/features/clothing/catalog';
import { clothingCatalog as compatClothingCatalog } from '@/utils/clothingCatalog';
import {
  ANY,
  DEFAULT_LIVING_FILTERS,
  filterLiving,
  livingItemName,
  livingLabel,
} from '@/utils/livingCatalog';
import { EMPTY_NEIGHBOR_GIFT_FILTER } from '@/utils/neighborGifts';
import { makeWorkbenchDom, type WorkbenchElement } from './stubs/workbenchDom';

const toastMock = vi.hoisted(() => Object.assign(vi.fn(), { dismiss: vi.fn() }));
const dropdowns = vi.hoisted(() => new Map<string, { value: string; onChange: (value: string) => void }>());
vi.mock('sonner', () => ({ toast: toastMock }));
vi.mock('@/components/handbook/HandbookItemIcon', () => ({ HandbookItemIcon: () => null }));
vi.mock('@/components/ui/SelectDropdown', async (original) => ({
  ...(await original<object>()),
  SelectDropdown: (props: { ariaLabel: string; value: string; onChange: (value: string) => void }) => {
    dropdowns.set(props.ariaLabel, props);
    return null;
  },
}));
vi.mock('@/services/backpackService', () => ({
  fetchBackpack: async () => ({ selected_key: 'default', active_key: null, sections: {} }),
}));
vi.mock('@/services/hostClient', async (original) => ({
  ...(await original<typeof import('@/services/hostClient')>()),
  watchJournal: () => () => undefined,
}));

import { ClothingWorkbenchModal } from '@/components/ClothingWorkbenchModal';

const FURNITURE_KEY = 'arrowpetit-furniture-owned-v1';

let dom: ReturnType<typeof makeWorkbenchDom>;
let root: Root;
let store: Map<string, string>;

beforeEach(async () => {
  setLanguage('zh-CN');
  toastMock.mockClear();
  dropdowns.clear();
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
const buttons = () => elements().filter((el) => el.tagName.toLowerCase() === 'button');
const click = (element: WorkbenchElement) => React.act(async () => element.click());

describe('clothing module groups and catalog mapping', () => {
  it('maps all 16 clothing slots into 4 groups and preserves compatibility catalog identity', () => {
    expect(compatClothingCatalog).toBe(clothingCatalog);
    expect(CLOTHING_GROUPS.map((group) => group.id)).toEqual(['wear', 'accessories', 'looks', 'tools']);
    const allSlots = CLOTHING_GROUPS.flatMap((group) => group.kinds);
    expect(allSlots).toHaveLength(16);
    expect(new Set(allSlots).size).toBe(16);

    const boots = clothingCatalog.byId.get('60270')!;
    expect(boots).toMatchObject({ name: '黑色马丁靴', kind: 'footwear', styles: ['帅气'] });
    expect(filterLiving(
      clothingCatalog,
      { ...DEFAULT_LIVING_FILTERS, group: 'looks', style: '帅气' },
      new Set(),
      'zh-CN',
      EMPTY_NEIGHBOR_GIFT_FILTER,
    )).toEqual([]);
    expect(filterLiving(
      clothingCatalog,
      { ...DEFAULT_LIVING_FILTERS, group: 'tools', style: '帅气' },
      new Set(),
      'zh-CN',
      EMPTY_NEIGHBOR_GIFT_FILTER,
    )).toEqual([]);

    // Non-Chinese labels for item 60270, slot and style.
    expect(/[\u4e00-\u9fff]/.test(livingItemName(boots, 'en-US'))).toBe(false);
    expect(/[\u4e00-\u9fff]/.test(livingLabel(clothingCatalog.kindName(boots.kind), 'en-US'))).toBe(false);
    expect(/[\u4e00-\u9fff]/.test(livingLabel('帅气', 'en-US'))).toBe(false);
  });
});

describe('clothing workbench group/slot/style flow and furniture isolation', () => {
  it('clears footwear when moving to accessories, handles empty style groups, and isolates progress from furniture', async () => {
    store.set(FURNITURE_KEY, JSON.stringify(['1753']));
    await render(React.createElement(ClothingWorkbenchModal, { open: true, variant: 'page', onClose: vi.fn() }));

    await click(buttons().find((btn) => btn.textContent.trim() === i18n.t('handbook.living.groups.wear'))!);
    await React.act(async () => dropdowns.get(i18n.t('handbook.living.kind'))!.onChange('footwear'));
    await React.act(async () => dropdowns.get(i18n.t('handbook.living.style'))!.onChange('帅气'));
    expect(elements().some((el) => el.getAttribute('data-living-card') === '60270')).toBe(true);

    // Switch to accessories: stale footwear slot clears to any, style stays 帅气.
    await click(buttons().find((btn) => btn.textContent.trim() === i18n.t('handbook.living.groups.accessories'))!);
    expect(dropdowns.get(i18n.t('handbook.living.kind'))!.value).toBe(ANY);
    expect(dropdowns.get(i18n.t('handbook.living.style'))!.value).toBe('帅气');
    const styledAccessoryCards = elements().filter((el) => el.getAttribute('data-living-card') !== null);
    expect(styledAccessoryCards.length).toBeGreaterThan(0);
    expect(styledAccessoryCards.some((el) => el.getAttribute('data-living-card') === '60270')).toBe(false);

    // Switch to looks while style is still 帅气 -> empty results.
    await click(buttons().find((btn) => btn.textContent.trim() === i18n.t('handbook.living.groups.looks'))!);
    expect(elements().filter((el) => el.getAttribute('data-living-card') !== null)).toHaveLength(0);

    // Clear style -> looks appear again.
    await React.act(async () => dropdowns.get(i18n.t('handbook.living.style'))!.onChange(ANY));
    const looksCard = elements().find((el) => el.getAttribute('data-living-card') !== null)!;
    const itemId = looksCard.getAttribute('data-living-card')!;

    // Marking and undoing clothing progress never modifies furniture progress.
    await click(looksCard.elements('button').find((el) => el.getAttribute('data-collect-icon') !== null)!);
    expect(JSON.parse(store.get(clothingCatalog.progressKey)!)).toEqual([itemId]);
    expect(JSON.parse(store.get(FURNITURE_KEY)!)).toEqual(['1753']);

    const undo = toastMock.mock.calls.at(-1)?.[1]?.action?.onClick as (() => void) | undefined;
    expect(undo).toBeTypeOf('function');
    await React.act(async () => undo!());
    expect(JSON.parse(store.get(clothingCatalog.progressKey)!)).toEqual([]);
    expect(JSON.parse(store.get(FURNITURE_KEY)!)).toEqual(['1753']);
  });
});
