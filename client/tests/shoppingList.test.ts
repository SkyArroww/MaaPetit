import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import {
  saveShoppingList,
  setShoppingQuantity,
  loadShoppingList,
  MAX_SHOPPING_ITEMS,
  normalizeShoppingName,
  planShoppingRemoval,
} from '@/aggregator/shoppingList';

const storageKey = 'arrowpetit.aggregator.favorites';
let values: Map<string, string>;

beforeEach(() => {
  values = new Map();
  vi.stubGlobal('localStorage', {
    getItem: (key: string) => values.get(key) ?? null,
    setItem: (key: string, value: string) => values.set(key, value),
  });
});

afterEach(() => vi.unstubAllGlobals());

describe('community shopping list', () => {
  it('protects pending and unconfirmed reminders while preserving unrelated items', () => {
    const sent = { id: 'a', itemName: 'ＡＢ', remindAt: 1, sentAt: 2 };
    const other = { id: 'b', itemName: 'abc', remindAt: 1 };
    const pending = { id: 'c', itemName: ' ab ', remindAt: 3 };
    expect(planShoppingRemoval('ab', [sent, other])).toEqual({ remaining: [other], needsConfirmation: false });
    for (const entry of [pending, { ...sent, id: 'd', unconfirmed: true }]) {
      expect(planShoppingRemoval('ab', [entry, sent, other])).toEqual({ remaining: [other], needsConfirmation: true });
    }
  });

  it('migrates favorites, merges sellers by normalized name and persists changes', () => {
    values.set(storageKey, JSON.stringify([{ itemName: 'ＡＢ', catalogCategory: '家具' }]));
    const list = loadShoppingList();
    expect(list[0].quantity).toBe(1);
    const next = setShoppingQuantity(list, { itemName: ' ab ' }, 3);
    saveShoppingList(next);
    expect(loadShoppingList()).toEqual([{ itemName: 'AB', quantity: 3, catalogCategory: '家具' }]);
    saveShoppingList(setShoppingQuantity(next, next[0], 0));
    expect(loadShoppingList()).toEqual([]);
  });

  it('recovers standalone reminders alongside full favorites without resetting quantities', () => {
    const full = Array.from({ length: MAX_SHOPPING_ITEMS }, (_, i) => ({ itemName: String(i), quantity: 3 }));
    saveShoppingList(full);
    values.set('arrowpetit.aggregator.itemSubscriptions', JSON.stringify([
      { id: 'a', itemName: '０', remindAt: 1 },
      { id: 'b', itemName: '桌子', remindAt: 2, sentAt: 3 },
      { id: 'c', itemName: '椅子', remindAt: 4 },
    ]));
    const list = loadShoppingList();
    expect(list).toEqual([...full, { itemName: '桌子', quantity: 1 }, { itemName: '椅子', quantity: 1 }]);
    saveShoppingList(list);
    values.delete('arrowpetit.aggregator.itemSubscriptions');
    expect(loadShoppingList()).toEqual(list);
  });

  it('places new items first and recognizes truncated names by Unicode code point', () => {
    const itemName = 'x'.repeat(63) + '😀tail';
    const list = setShoppingQuantity([{ itemName: 'other', quantity: 1 }], { itemName }, 1);
    expect(list[0].itemName.endsWith('😀')).toBe(true);
    expect(normalizeShoppingName(list[0].itemName)).toBe(normalizeShoppingName(itemName));
    expect(setShoppingQuantity(list, { itemName }, 2)[0].quantity).toBe(2);
  });

  it('allows quantity changes but no new products at the limit', () => {
    const list = Array.from({ length: MAX_SHOPPING_ITEMS }, (_, i) => ({ itemName: String(i), quantity: 1 }));
    expect(setShoppingQuantity(list, { itemName: 'extra' }, 2)).toEqual(list);
    expect(setShoppingQuantity(list, list[0], 2)[0].quantity).toBe(2);
  });

  it('repairs malformed quantities without discarding saved products', () => {
    const quantities = [-1, 0, 1.5, '2', null, 8];
    values.set(storageKey, JSON.stringify(quantities.map((quantity, i) => ({ itemName: String(i), quantity }))));
    expect(loadShoppingList().map(item => item.quantity)).toEqual([1, 1, 1, 1, 1, 8]);
  });

  it('remains usable when localStorage reads or writes throw', () => {
    vi.stubGlobal('localStorage', {
      getItem: () => { throw new Error('storage read blocked'); },
      setItem: () => { throw new Error('storage write blocked'); },
    });

    expect(loadShoppingList()).toEqual([]);
    expect(() => saveShoppingList([{ itemName: '桌上摆件', quantity: 1 }])).not.toThrow();
  });

  it('ignores malformed entries and strips publisher, code, and listing fields from stored records', () => {
    values.set(storageKey, JSON.stringify([
      { itemName: '桌上摆件', authorName: 'fixture', starCode: 'AB12CD34', id: 'listing-1' },
      { itemName: ' 桌上摆件 ', catalogQuality: '蓝色', authorName: 'other' },
      { itemName: 5 },
      null,
    ]));

    expect(loadShoppingList()).toEqual([{ itemName: '桌上摆件', quantity: 1 }]);
  });
});
