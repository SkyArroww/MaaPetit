import { collectedIngredients } from '../src/utils/albumProgress';
import { creatures } from '../src/utils/handbookCreatures';
import { CROP_CATALOG } from '../src/utils/cropPlantingData';
import { flowerTargets } from '../src/utils/handbookFlowers';
import { flowerKey } from '../src/utils/flowerHybrid';
import { MATERIAL_PRICES } from '../src/utils/materialPrices';
import atlasSlots from '../../resource/data/cuisine_slot_items.json';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import type { CuisineInventory } from '@/services/cuisineRecordService';
import { knownTotal, mayBe, possibleTotal, stockLevels } from '@/utils/cuisineInventory';

const inventory = (extra: Partial<CuisineInventory> = {}): CuisineInventory => ({
  items: { 41002: [1, 0, 2], 30001: [4] },
  source: 'scan',
  updated_at: '2026-12-18T08:00:00Z',
  ...extra,
});

describe('cuisine inventory states', () => {
  it('reads an old record as complete with nothing unread', () => {
    const old = inventory();
    expect(knownTotal(old, '41002')).toBe(3);
    expect(possibleTotal(old, '41002')).toBe(3);
    expect(possibleTotal(old, '99999')).toBe(0);
    expect(stockLevels(old).get('41002')).toEqual({ counts: [1, 0, 2], carried: [0, 0, 0], unknown: [false, false, false], unknownStars: false });
  });

  it('lets an unread stack be only what its quality or name allows', () => {
    expect(mayBe({ rank: 0, stars: 1, count: 2 }, '41002')).toBe(true); // 草鱼 is white
    expect(mayBe({ rank: 1, stars: 1, count: 2 }, '41002')).toBe(false);
    expect(mayBe({ rank: null, stars: 0, count: null }, '41002')).toBe(true);
    expect(mayBe({ rank: 0, stars: 0, count: null, material: '30001' }, '41002')).toBe(false);
    const unread = inventory({ unresolved: [{ rank: 0, stars: 1, count: 2 }, { rank: 0, stars: 3, count: null, material: '30001' }] });
    expect(possibleTotal(unread, '41002')).toBe(5);
    expect(possibleTotal(unread, '30001')).toBe(Infinity);
    expect(knownTotal(unread, '30001')).toBe(4);
  });

  it('shows the levels a partial scan did not see with their old counts, and unread levels as unknown', () => {
    const partial = inventory({
      coverage: 'partial',
      carried: { 41002: [0, 5, 0], 41006: [7] },
      carried_at: '2026-12-01T08:00:00Z',
      unresolved: [{ rank: 0, stars: 2, count: null, material: '41003' }, { rank: 0, stars: 0, count: 1, material: '41002' }],
    });
    const levels = stockLevels(partial);
    expect(levels.get('41002')).toEqual({ counts: [1, 0, 2], carried: [0, 5, 0], unknown: [false, false, false], unknownStars: true });
    expect(levels.get('41006')).toMatchObject({ counts: [0], carried: [7] });
    expect(levels.get('41003')).toMatchObject({ counts: [0, 0, 0], unknown: [false, true, false] });
    expect(possibleTotal(partial, '99999')).toBe(Infinity);
    // Carried counts belong to a partial scan only.
    expect(stockLevels(inventory({ carried: { 41006: [7] } })).has('41006')).toBe(false);
  });
});

describe('a material seen only without its stars', () => {
  it('gets its three star levels', () => {
    const levels = stockLevels({
      items: {},
      source: 'scan',
      updated_at: null,
      unresolved: [{ rank: 0, stars: 0, count: null, material: '41001' }],
    } as never);
    expect(levels.get('41001')).toEqual({ counts: [0, 0, 0], carried: [0, 0, 0], unknown: [false, false, false], unknownStars: true });
  });
});

describe('collected ingredients for the cooking inventory scan', () => {
  const values = new Map<string, string>();

  beforeEach(() => {
    values.clear();
    vi.stubGlobal('localStorage', {
      getItem: (key: string) => values.get(key) ?? null,
      setItem: (key: string, value: string) => values.set(key, value),
      removeItem: (key: string) => values.delete(key),
    });
  });

  const material = (name: string) => MATERIAL_PRICES.find((item) => item.name === name)!;

  afterEach(() => vi.unstubAllGlobals());

  it('reports nothing when no handbook progress was saved', () => {
    expect(collectedIngredients()).toEqual({ items: [], categories: [] });
  });

  it('maps owned creatures, crops and flowers to material ids and lists only saved groups', () => {
    const fish = creatures.find((c) => c.names['zh-CN'] === '罗非鱼')!;
    const insect = creatures.find((c) => c.kind === 'insect')!;
    values.set('arrowpetit-creature-owned-v1', JSON.stringify([fish.id, insect.id]));
    const tomato = CROP_CATALOG.flatMap((c) => c.fruits).find((f) => f.name === '番茄')!;
    values.set('arrowpetit-crop-owned-v1', JSON.stringify([tomato.id]));

    const result = collectedIngredients();
    expect(result.categories).toEqual(['aquatic', 'coastal', 'crop']);
    expect(result.items).toEqual([String(material('罗非鱼').id), String(material('番茄').id)].sort());
  });

  it('treats corrupt progress as unknown rather than empty', () => {
    values.set('arrowpetit-flower-owned-v1', '{bad');
    expect(collectedIngredients().categories).toEqual([]);
  });

  it('can reach every album-covered ingredient used in recipes', () => {
    values.set('arrowpetit-creature-owned-v1', JSON.stringify(creatures.map((c) => c.id)));
    values.set('arrowpetit-crop-owned-v1', JSON.stringify(CROP_CATALOG.flatMap((c) => c.fruits.map((f) => f.id))));
    values.set('arrowpetit-flower-owned-v1', JSON.stringify([...flowerTargets.values()].map(({ family, color }) => flowerKey(family, color))));
    const reached = new Set(collectedIngredients().items);
    const used = new Set(Object.values(atlasSlots as Record<string, string[][]>).flat(2));
    expect(used.size).toBeGreaterThan(150);
    const missing = MATERIAL_PRICES
      .filter((m) => ['aquatic', 'coastal', 'crop', 'flower'].includes(m.category) && used.has(m.name))
      .filter((m) => !reached.has(String(m.id)))
      .map((m) => m.name);
    expect(missing).toEqual([]);
  });
});
