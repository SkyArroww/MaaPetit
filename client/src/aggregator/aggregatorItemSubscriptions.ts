import type { AggregatorItem } from '@/market/contract';
import { normalizeAlertStarCode, pickItemStarCode } from '@/market/listingRules';
import { subscriptionSettlement, type SubscriptionResult } from './subscriptionSettlement';

export interface AggregatorItemSubscription {
  id: string;
  itemName: string;
  remindAt: number;
  sentAt?: number;
  unconfirmed?: true;
  pendingRequestId?: string;
}

const STORAGE_KEY = 'arrowpetit.aggregator.itemSubscriptions';
export const AGGREGATOR_ITEM_SUBSCRIPTIONS_UPDATED = 'aggregator-item-subscriptions-updated';
export const MAX_ITEM_SUBSCRIPTIONS = 100;
export const MAX_ITEMS_PER_REMINDER = 10;
export const MAX_STAR_CODES_PER_ITEM = 5;

function clipCodePoints(value: string, limit: number): string {
  return Array.from(value).slice(0, limit).join('');
}

export function normalizeSubscriptionItemName(value: string): string {
  return clipCodePoints(value.normalize('NFKC').trim().replace(/\s+/g, ' '), 64).toLocaleLowerCase();
}

function sanitizeName(value: string): string {
  return clipCodePoints(value.normalize('NFKC').trim().replace(/\s+/g, ' '), 64);
}

function sanitizeSubscription(value: unknown): AggregatorItemSubscription | null {
  if (!value || typeof value !== 'object' || Array.isArray(value)) return null;
  const raw = value as Record<string, unknown>;
  if (typeof raw.id !== 'string' || typeof raw.itemName !== 'string') return null;
  const itemName = sanitizeName(raw.itemName);
  const remindAt = Number(raw.remindAt);
  if (!raw.id || !itemName || !Number.isFinite(remindAt) || remindAt <= 0) return null;
  const result: AggregatorItemSubscription = { id: raw.id.slice(0, 96), itemName, remindAt };
  if (Number.isFinite(Number(raw.sentAt)) && Number(raw.sentAt) > 0) result.sentAt = Number(raw.sentAt);
  if (result.sentAt && raw.unconfirmed === true) {
    result.unconfirmed = true;
    if (typeof raw.pendingRequestId === 'string' && raw.pendingRequestId.length <= 64) {
      result.pendingRequestId = raw.pendingRequestId;
    }
  }
  return result;
}

export function sanitizeAggregatorItemSubscriptions(value: unknown): AggregatorItemSubscription[] {
  if (!Array.isArray(value)) return [];
  const seenIds = new Set<string>();
  const result: AggregatorItemSubscription[] = [];
  for (const candidate of value) {
    const subscription = sanitizeSubscription(candidate);
    if (!subscription || seenIds.has(subscription.id)) continue;
    seenIds.add(subscription.id);
    result.push(subscription);
    if (result.length >= MAX_ITEM_SUBSCRIPTIONS) break;
  }
  return result;
}

export function loadAggregatorItemSubscriptions(): AggregatorItemSubscription[] {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    return raw ? sanitizeAggregatorItemSubscriptions(JSON.parse(raw)) : [];
  } catch {
    return [];
  }
}

export function saveAggregatorItemSubscriptions(subscriptions: readonly AggregatorItemSubscription[]): boolean {
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(sanitizeAggregatorItemSubscriptions(subscriptions)));
    if (typeof window !== 'undefined') window.dispatchEvent(new Event(AGGREGATOR_ITEM_SUBSCRIPTIONS_UPDATED));
    return true;
  } catch {
    return false;
  }
}

const settlement = subscriptionSettlement();
export const retryShoppingSettlement = settlement.flush;

/** The existing sentAt/unconfirmed fields also protect a downgrade to P4. */
export async function persistShoppingDispatch(
  items: readonly AggregatorItemSubscription[],
  requestId: string,
  now: number,
  send: () => Promise<SubscriptionResult>,
  currentBatch: () => boolean = () => true,
): Promise<SubscriptionResult> {
  if (!settlement.flush()) return false;
  const current = loadAggregatorItemSubscriptions();
  const eligible = new Map(items.map(item => [item.id, item]));
  const marked = current.map(item => !item.sentAt && eligible.get(item.id)?.remindAt === item.remindAt
    && eligible.get(item.id)?.itemName === item.itemName
    ? { ...item, sentAt: now, unconfirmed: true as const, pendingRequestId: requestId }
    : item);
  if (marked.filter(item => item.pendingRequestId === requestId).length !== items.length) return false;
  return settlement.dispatch(currentBatch, () => saveAggregatorItemSubscriptions(marked), send, accepted => {
    const settled = loadAggregatorItemSubscriptions().map(item => item.pendingRequestId === requestId
      ? { ...item, sentAt: accepted ? item.sentAt : undefined, unconfirmed: undefined, pendingRequestId: undefined }
      : item);
    return saveAggregatorItemSubscriptions(settled);
  });
}

function createSubscriptionId(): string {
  try {
    if (typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function') return crypto.randomUUID();
  } catch { /* use the timestamp fallback below */ }
  return `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 10)}`;
}

export type AddSubscriptionResult = {
  subscriptions: AggregatorItemSubscription[];
  status: 'added' | 'duplicate' | 'invalid' | 'limit';
};

export function addAggregatorItemSubscription(
  subscriptions: readonly AggregatorItemSubscription[],
  itemName: string,
  remindAt: number,
): AddSubscriptionResult {
  const current = sanitizeAggregatorItemSubscriptions(subscriptions);
  const cleanName = sanitizeName(itemName);
  if (!cleanName || !Number.isFinite(remindAt) || remindAt <= 0) return { subscriptions: current, status: 'invalid' };
  const normalizedName = normalizeSubscriptionItemName(cleanName);
  if (current.some((item) => normalizeSubscriptionItemName(item.itemName) === normalizedName && item.remindAt === remindAt)) {
    return { subscriptions: current, status: 'duplicate' };
  }
  if (current.length >= MAX_ITEM_SUBSCRIPTIONS) return { subscriptions: current, status: 'limit' };
  return {
    subscriptions: [{ id: createSubscriptionId(), itemName: cleanName, remindAt }, ...current],
    status: 'added',
  };
}

export function removeAggregatorItemSubscription(
  subscriptions: readonly AggregatorItemSubscription[],
  id: string,
): AggregatorItemSubscription[] {
  return sanitizeAggregatorItemSubscriptions(subscriptions).filter((item) => item.id !== id);
}

export function defaultAggregatorReminderTime(now = Date.now()): number {
  const date = new Date(now);
  date.setDate(date.getDate() + 1);
  date.setHours(9, 0, 0, 0);
  return date.getTime();
}

export function toDateTimeLocalValue(timestamp: number): string {
  const date = new Date(timestamp - new Date(timestamp).getTimezoneOffset() * 60_000);
  return date.toISOString().slice(0, 16);
}

function itemNameTokens(value: string): string[] {
  return value.split(/[\n,，、;；/|+＋]+/).map((token) => normalizeSubscriptionItemName(token)).filter(Boolean);
}

export interface ListingMatchOptions {
  resolveCanonical?: (token: string) => string | null;
  formatName?: (name: string) => string;
}

export function listingMatchesSubscription(
  itemName: string,
  listingName: string,
  options?: ListingMatchOptions,
): boolean {
  const target = normalizeSubscriptionItemName(itemName);
  const listing = normalizeSubscriptionItemName(listingName);
  if (!target || !listing) return false;
  if (target === listing) return true;
  const subRawTokens = itemNameTokens(itemName);
  const listRawTokens = itemNameTokens(listingName);
  const listingTokens = new Set(listRawTokens);
  if (subRawTokens.some((token) => listingTokens.has(token))) return true;

  if (options?.resolveCanonical) {
    const resolvedWhole = options.resolveCanonical(itemName);
    if (resolvedWhole) {
      const normalizedWhole = normalizeSubscriptionItemName(resolvedWhole);
      if (normalizedWhole === listing || listingTokens.has(normalizedWhole)) return true;
    }
    for (const token of subRawTokens) {
      const resolved = options.resolveCanonical(token);
      if (resolved && listingTokens.has(normalizeSubscriptionItemName(resolved))) return true;
    }
  }

  if (options?.formatName) {
    const format = options.formatName;
    const localizedListingWhole = normalizeSubscriptionItemName(format(listingName));
    const localizedTargetWhole = normalizeSubscriptionItemName(format(itemName));
    if (localizedListingWhole && (localizedListingWhole === target || localizedListingWhole === localizedTargetWhole)) {
      return true;
    }
    const localizedListingTokens = new Set(
      listRawTokens.map((token) => normalizeSubscriptionItemName(format(token))).filter(Boolean),
    );
    if (subRawTokens.some((token) => {
      const localizedSub = normalizeSubscriptionItemName(format(token));
      return localizedListingTokens.has(token) || (Boolean(localizedSub) && localizedListingTokens.has(localizedSub));
    })) {
      return true;
    }
  }

  return false;
}

function starCode(item: AggregatorItem): string {
  return normalizeAlertStarCode(pickItemStarCode(item));
}

export interface AggregatorReminderTextLabels {
  noListings: string;
  noStarCodes: string;
  starCodes: string;
  formatItemName?: (itemName: string) => string;
  resolveCanonical?: (token: string) => string | null;
  listSeparator?: string;
}

const defaultReminderTextLabels: AggregatorReminderTextLabels = {
  noListings: '当前没有查到在售记录。',
  noStarCodes: '查到在售记录，但没有可用星空码。',
  starCodes: '星空码',
};

export function isActiveShoppingListing(itemName: string, item: AggregatorItem, options?: ListingMatchOptions): boolean {
  const status = String(item.status ?? 'active').trim().toLocaleLowerCase().replace(/[\s-]+/g, '_');
  return !['closed', 'fulfilled', 'sold_out', 'sold', 'completed'].includes(status)
    && listingMatchesSubscription(itemName, String(item.item_name ?? ''), options);
}

export function buildAggregatorReminderItemText(
  itemName: string,
  listings: readonly AggregatorItem[],
  labels: AggregatorReminderTextLabels = defaultReminderTextLabels,
): string {
  const displayName = labels.formatItemName ? labels.formatItemName(itemName) : itemName;
  const sep = labels.listSeparator ?? '、';
  const matchOptions: ListingMatchOptions | undefined = labels.resolveCanonical || labels.formatItemName
    ? { resolveCanonical: labels.resolveCanonical, formatName: labels.formatItemName }
    : undefined;
  const matches = listings.filter(item => isActiveShoppingListing(itemName, item, matchOptions));
  if (!matches.length) return `${displayName}\n${labels.noListings}`;
  const codes = [...new Set(matches.map(starCode).filter(Boolean))].slice(0, MAX_STAR_CODES_PER_ITEM);
  if (!codes.length) return `${displayName}\n${labels.noStarCodes}`;
  return `${displayName}\n${labels.starCodes}：${codes.join(sep)}`;
}

export interface DueSubscriptionDispatchResult {
  sentIds: string[];
  retryIds: string[];
  unconfirmed?: boolean;
}

export async function dispatchDueAggregatorItemSubscriptions(
  subscriptions: readonly AggregatorItemSubscription[],
  now: number,
  lookup: (itemName: string) => Promise<readonly AggregatorItem[]>,
  notify: (content: string, items: readonly AggregatorItemSubscription[]) => Promise<SubscriptionResult>,
  formatItem = buildAggregatorReminderItemText,
  filterPending: (items: readonly AggregatorItemSubscription[]) => readonly AggregatorItemSubscription[] = (items) => items,
): Promise<DueSubscriptionDispatchResult> {
  const due = sanitizeAggregatorItemSubscriptions(subscriptions)
    .filter((item) => !item.sentAt && item.remindAt <= now)
    .sort((left, right) => left.remindAt - right.remindAt)
    .slice(0, MAX_ITEMS_PER_REMINDER);
  if (!due.length) return { sentIds: [], retryIds: [] };

  const ready: Array<{ subscription: AggregatorItemSubscription; text: string }> = [];
  const retryIds: string[] = [];
  for (const subscription of due) {
    try {
      const listings = await lookup(subscription.itemName);
      ready.push({ subscription, text: formatItem(subscription.itemName, listings) });
    } catch {
      retryIds.push(subscription.id);
    }
  }
  if (!ready.length) return { sentIds: [], retryIds };
  const pending = filterPending(ready.map(({ subscription }) => subscription));
  const pendingKeys = new Set(pending.map((item) => `${item.id}\u0000${item.remindAt}`));
  const sendItems = ready.filter(({ subscription }) => pendingKeys.has(`${subscription.id}\u0000${subscription.remindAt}`));
  if (!sendItems.length) return { sentIds: [], retryIds };

  let delivered: SubscriptionResult;
  try {
    delivered = await notify(sendItems.map(({ text }) => text).join('\n\n'), sendItems.map(({ subscription }) => subscription));
  } catch {
    delivered = false;
  }
  if (!delivered) return { sentIds: [], retryIds: [...new Set([...retryIds, ...sendItems.map(({ subscription }) => subscription.id)])] };
  return {
    sentIds: delivered === true ? sendItems.map(({ subscription }) => subscription.id) : [],
    retryIds,
    unconfirmed: delivered === 'unconfirmed',
  };
}
