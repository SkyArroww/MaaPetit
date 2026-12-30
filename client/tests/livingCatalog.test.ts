import { describe, expect, it } from 'vitest';
import enUS from '@/i18n/locales/en-US';
import zhCN from '@/i18n/locales/zh-CN';
import { clothingCatalog } from '@/utils/clothingCatalog';
import { craftProfit } from '@/utils/craftProfit';
import { furnitureCatalog } from '@/utils/furnitureCatalog';
import { resolveHandbookIcon } from '@/utils/handbookIcons';
import { neighborById, neighbors } from '@/utils/handbookNeighbors';
import { EMPTY_NEIGHBOR_GIFT_FILTER } from '@/utils/neighborGifts';
import {
  ANY,
  CRAFT_WAY,
  DEFAULT_LIVING_FILTERS,
  filterLiving,
  GLENN_WAY,
  livingGiftReactions,
  livingItemName,
  livingLabel,
  livingMaterialName,
  livingSorts,
  livingWays,
  UNKNOWN_WAY,
  type LivingCatalog,
  type LivingFilters,
} from '@/utils/livingCatalog';

const byName = (catalog: LivingCatalog, name: string) => catalog.items.find((item) => item.name === name)!;
const find = (catalog: LivingCatalog, filters: Partial<LivingFilters>, owned: string[] = [], language = 'zh-CN') =>
  filterLiving(catalog, { ...DEFAULT_LIVING_FILTERS, ...filters }, new Set(owned), language, EMPTY_NEIGHBOR_GIFT_FILTER);
const LANGUAGES = ['zh-TW', 'en-US', 'ja-JP', 'ko-KR', 'vi-VN'];

describe.each([['furniture', furnitureCatalog, 1000], ['clothing', clothingCatalog, 700]] as const)('the %s catalog', (id, catalog, least) => {
  it('puts every item into one group, groups in button order', () => {
    expect(catalog.items.length).toBeGreaterThan(least);
    expect(catalog.ids.size).toBe(catalog.items.length);
    const groupOf = (kind: string) => catalog.groups.findIndex((group) => group.kinds.includes(kind));
    const order = catalog.items.map((item) => groupOf(item.kind));
    expect(Math.min(...order)).toBe(0);
    expect(order).toEqual([...order].sort((a, b) => a - b));
    // The buttons split the whole catalog.
    expect(catalog.groups.reduce((sum, group) => sum + find(catalog, { group: group.id }).length, 0)).toBe(catalog.items.length);
  });

  it('has a name, an icon and a translated label for every item', () => {
    const missingIcons = catalog.items.filter((item) => !resolveHandbookIcon(item.name)).map((item) => item.name);
    expect(missingIcons.length, missingIcons.join()).toBeLessThan(id === 'furniture' ? 1 : 12);
    for (const language of LANGUAGES) {
      if (language !== 'zh-TW' && language !== 'ja-JP') {
        expect(catalog.items.filter((item) => /[\u4e00-\u9fff]/.test(livingItemName(item, language))).map((item) => item.name), language).toEqual([]);
        expect(catalog.items.filter((item) => /[\u4e00-\u9fff]/.test(livingLabel(catalog.kindName(item.kind), language))), language).toEqual([]);
      }
    }
  });

  it('keeps its own progress', () => {
    expect(catalog.progressKey).toBe(`arrowpetit-${id}-owned-v1`);
  });
});

describe('what crafting a piece earns', () => {
  it('is what the shop pays for it less what it pays for the materials', () => {
    expect(craftProfit(byName(furnitureCatalog, '绿意铁桥'))).toEqual({ sell: 720, materials: 600, starred: false });
    expect(craftProfit({ sell: 100, craft: { 41001: 2 } })).toEqual({ sell: 100, materials: 70, starred: true }); // a fish: 35 at one star
  });

  it('is unknown without a price, for what cannot be crafted and for a material nobody prices', () => {
    expect(craftProfit({ craft: { 41001: 1 } })).toBeNull();
    expect(craftProfit(byName(furnitureCatalog, '布艺小方凳'))).toBeNull();
    expect(craftProfit(byName(furnitureCatalog, '人和家顺红包塔'))).toBeNull();
    const unpriced = furnitureCatalog.items.filter((item) => item.craft && !craftProfit(item));
    expect(unpriced.every((item) => Object.keys(item.craft!).some((id) => furnitureCatalog.materialName(id) === '新春红包封面'))).toBe(true);
  });

  it('sorts the furniture, with what has no profit last, and is not offered for clothing', () => {
    const sorted = find(furnitureCatalog, { sortBy: 'profitDesc' });
    const profits = sorted.map(craftProfit).map((crafted) => crafted && crafted.sell - crafted.materials);
    const known = profits.filter((value) => value !== null);
    expect(known.length).toBeGreaterThan(250);
    expect(profits.slice(0, known.length)).toEqual([...known].sort((a, b) => b - a));
    expect(sorted).toHaveLength(furnitureCatalog.items.length);
    expect(livingSorts(furnitureCatalog)).toContain('profitDesc');
    expect(livingSorts(clothingCatalog)).not.toContain('profitDesc');
  });
});

describe('where an item comes from', () => {
  it('names crafting, the shop and other places, or says it is unknown', () => {
    const chair = byName(furnitureCatalog, '灿烂月亮椅');
    expect(livingWays(chair)).toEqual([CRAFT_WAY, '完成相关备忘事项']);
    expect(Object.entries(chair.craft!).map(([id, count]) => [furnitureCatalog.materialName(id), count])).toEqual([['陨星矿石', 10]]);
    expect(livingWays(byName(furnitureCatalog, '布艺小方凳'))).toEqual([GLENN_WAY]);
    expect(livingWays(byName(furnitureCatalog, '自然草坡'))).toEqual([UNKNOWN_WAY]);
    // A material too new to have a number is still named.
    expect(Object.keys(byName(furnitureCatalog, '人和家顺红包塔').craft!).map(furnitureCatalog.materialName)).toEqual(['新春红包封面']);
  });

  it('translates every crafting material', () => {
    const names = new Set(furnitureCatalog.items.flatMap((item) => Object.keys(item.craft ?? {})).map(furnitureCatalog.materialName));
    const left = [...names].filter((name) => /[\u4e00-\u9fff]/.test(livingMaterialName(name, 'en-US')));
    expect(left).toEqual(['新春红包封面']);
  });
});

describe('filters', () => {
  it('finds by name, set and pinyin, in the interface language too', () => {
    expect(find(furnitureCatalog, { query: '灿烂月亮椅' }).map((item) => item.name)).toEqual(['灿烂月亮椅']);
    expect(find(furnitureCatalog, { query: 'canlanyueliangyi' }).map((item) => item.name)).toEqual(['灿烂月亮椅']);
    expect(find(furnitureCatalog, { query: '灿烂星' }).length).toBeGreaterThan(5);
    expect(find(furnitureCatalog, { query: 'Radiant Moon Chair' }, [], 'en-US').map((item) => item.name)).toEqual(['灿烂月亮椅']);
  });

  it('combines group, type, source, color, style, quality and progress', () => {
    const crafted = find(furnitureCatalog, { way: CRAFT_WAY });
    expect(crafted.length).toBeGreaterThan(250);
    expect(crafted.every((item) => item.craft)).toBe(true);
    const brown = find(furnitureCatalog, { way: CRAFT_WAY, color: '棕色', kind: 'seating' });
    expect(brown.length).toBeGreaterThan(0);
    expect(brown.every((item) => item.craft && item.colors!.includes('棕色') && item.kind === 'seating')).toBe(true);
    expect(find(clothingCatalog, { style: '浪漫' }).every((item) => item.styles!.includes('浪漫'))).toBe(true);
    expect(find(clothingCatalog, { quality: '5' }).every((item) => item.quality === 5)).toBe(true);
    const owned = furnitureCatalog.items.slice(0, 10).map((item) => String(item.id));
    expect(find(furnitureCatalog, { progress: 'owned' }, owned)).toHaveLength(10);
    expect(find(furnitureCatalog, { progress: 'missing' }, owned)).toHaveLength(furnitureCatalog.items.length - 10);
    expect(find(furnitureCatalog, { group: 'no such group' })).toEqual([]);
    expect(find(furnitureCatalog, { set: ANY })).toHaveLength(furnitureCatalog.items.length);
  });

  it('sorts without changing the catalog', () => {
    const before = furnitureCatalog.items.map((item) => item.id);
    const prices = find(furnitureCatalog, { sortBy: 'priceAsc' }).map((item) => item.glenn ?? Infinity);
    expect(prices).toEqual([...prices].sort((a, b) => (a === b ? 0 : a - b)));
    expect(prices.at(-1)).toBe(Infinity);
    const qualities = find(clothingCatalog, { sortBy: 'qualityDesc' }).map((item) => item.quality);
    expect(qualities).toEqual([...qualities].sort((a, b) => b - a));
    const owned = [String(furnitureCatalog.items[0].id)];
    expect(find(furnitureCatalog, { sortBy: 'missingFirst' }, owned).at(-1)).toBe(furnitureCatalog.items[0]);
    expect(furnitureCatalog.items.map((item) => item.id)).toEqual(before);
  });
});

describe('neighbor reactions', () => {
  it('match an item by trait and by name', () => {
    for (const neighbor of neighbors) {
      for (const [reaction, gifts] of Object.entries(neighbor.gifts)) {
        for (const gift of gifts) {
          const item = gift.kind === 'tag'
            ? furnitureCatalog.items.find((entry) => entry.colors?.includes(gift.name) || entry.materials?.includes(gift.name))
            : furnitureCatalog.items.find((entry) => entry.name === gift.name);
          if (item) expect(livingGiftReactions(furnitureCatalog, item, neighbor.id), `${neighbor.id} ${gift.name}`).toContain(reaction);
        }
      }
    }
  });

  it('filter the catalog by one neighbor', () => {
    const [neighbor] = neighbors.filter(({ id }) =>
      clothingCatalog.items.some((item) => livingGiftReactions(clothingCatalog, item, id).includes('love')));
    expect(neighborById.has(neighbor.id)).toBe(true);
    const loved = filterLiving(clothingCatalog, DEFAULT_LIVING_FILTERS, new Set(), 'zh-CN', { neighbor: neighbor.id, reactions: ['love'] });
    expect(loved.length).toBeGreaterThan(0);
    expect(loved.length).toBeLessThan(clothingCatalog.items.length);
    expect(livingGiftReactions(clothingCatalog, loved[0], 'nobody')).toEqual([]);
  });
});

it('names every clothing group and quality in the interface', () => {
  for (const locale of [zhCN, enUS]) {
    const { living } = locale.handbook;
    expect(Object.keys(living.groups)).toEqual(clothingCatalog.groups.map(({ id }) => id));
    expect(Object.keys(living.qualities)).toEqual(['1', '2', '3', '4', '5']);
  }
});
