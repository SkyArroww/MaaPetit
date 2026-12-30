import { type AggregatorItemSubscription, loadAggregatorItemSubscriptions, MAX_ITEM_SUBSCRIPTIONS } from './aggregatorItemSubscriptions';

export interface ShoppingItem {
  itemName: string;
  quantity: number;
  catalogCategory?: string;
  catalogQuality?: string;
}

// Keep the old key so saved products become shopping list entries with quantity one.
const STORAGE_KEY = 'arrowpetit.aggregator.favorites';
export const MAX_SHOPPING_ITEMS = 500;

const truncateCodePoints = (value: string, max: number) => Array.from(value).slice(0, max).join('');

function formatShoppingName(value: string): string {
  return truncateCodePoints(value.normalize('NFKC').trim().replace(/\s+/g, ' '), 64);
}

export function normalizeShoppingName(value: string): string {
  return formatShoppingName(value).toLocaleLowerCase();
}

function sanitizeItem(value: unknown): ShoppingItem | null {
  if (!value || typeof value !== 'object' || Array.isArray(value)) return null;
  const raw = value as Record<string, unknown>;
  if (typeof raw.itemName !== 'string') return null;
  const itemName = formatShoppingName(raw.itemName);
  if (!itemName) return null;
  const quantity = typeof raw.quantity === 'number' && Number.isSafeInteger(raw.quantity) && raw.quantity > 0
    ? raw.quantity : 1;
  const item: ShoppingItem = { itemName, quantity };
  if (typeof raw.catalogCategory === 'string' && raw.catalogCategory.trim()) {
    item.catalogCategory = truncateCodePoints(raw.catalogCategory.trim(), 32);
  }
  if (typeof raw.catalogQuality === 'string' && raw.catalogQuality.trim()) {
    item.catalogQuality = truncateCodePoints(raw.catalogQuality.trim(), 32);
  }
  return item;
}

function sanitizeList(value: unknown): ShoppingItem[] {
  if (!Array.isArray(value)) return [];
  const unique = new Map<string, ShoppingItem>();
  for (const candidate of value) {
    const item = sanitizeItem(candidate);
    if (!item) continue;
    const key = normalizeShoppingName(item.itemName);
    if (!unique.has(key)) unique.set(key, item);
    // Existing reminders must remain manageable even with a full legacy favorites list.
    if (unique.size >= MAX_SHOPPING_ITEMS + MAX_ITEM_SUBSCRIPTIONS) break;
  }
  return [...unique.values()];
}

export function loadShoppingList(): ShoppingItem[] {
  let saved: ShoppingItem[] = [];
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (raw) saved = sanitizeList(JSON.parse(raw));
  } catch {
    // Reminders are stored separately and can still be recovered.
  }
  const reminders = loadAggregatorItemSubscriptions();
  return reminders.length ? sanitizeList([...saved, ...reminders]) : saved;
}

export function saveShoppingList(items: ShoppingItem[]): void {
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(sanitizeList(items)));
  } catch {
    // Keep the page usable when storage is unavailable.
  }
}

// Only retain product information. Different sellers of the same item share a quantity.
// Reminders are also a source of shopping list entries when the app starts.
export function planShoppingRemoval(itemName: string, reminders: AggregatorItemSubscription[]) {
  const key = normalizeShoppingName(itemName);
  let needsConfirmation = false;
  const remaining = reminders.filter(entry => {
    if (normalizeShoppingName(entry.itemName) !== key) return true;
    if (!entry.sentAt || entry.unconfirmed) needsConfirmation = true;
    return false;
  });
  return { remaining, needsConfirmation };
}

export function setShoppingQuantity(
  list: readonly ShoppingItem[],
  product: Omit<ShoppingItem, 'quantity'>,
  quantity: number,
): ShoppingItem[] {
  const key = normalizeShoppingName(product.itemName);
  const index = list.findIndex(item => normalizeShoppingName(item.itemName) === key);
  if (quantity === 0) return list.filter((_, i) => i !== index);
  if (!Number.isSafeInteger(quantity) || quantity < 1) return [...list];
  if (index >= 0) return list.map((item, i) => i === index ? { ...item, quantity } : item);
  const item = sanitizeItem({ ...product, quantity });
  return item && list.length < MAX_SHOPPING_ITEMS ? [item, ...list] : [...list];
}
