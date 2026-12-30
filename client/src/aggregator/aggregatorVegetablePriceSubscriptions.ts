import { uiLanguage } from '@/i18n';
import type { AggregatorFetchRequest, AggregatorItem } from '@/market/contract';
import { aggregatorWindowKey, CROP_PRICE_RANGES, isValidCropPrice, normalizeAlertStarCode, parseCropsData, pickItemStarCode } from '@/market/listingRules';
import { subscriptionSettlement, type SubscriptionResult } from './subscriptionSettlement';

export interface AggregatorVegetablePriceSubscription {
  id: string;
  crop: string;
  target: number;
  otherWindows?: string[];
  lastNotifiedWindow?: string;
  lastNotifiedPrice?: number;
  pendingRequestId?: string;
}

export interface AggregatorVegetablePriceAlert {
  subscription: AggregatorVegetablePriceSubscription;
  windowKey: string;
  price: number;
  crops: string[];
  starCodes: string[];
}

const STORAGE_KEY = 'arrowpetit.aggregator.vegetablePriceSubscriptions';
export const AGGREGATOR_VEGETABLE_PRICE_SUBSCRIPTIONS_UPDATED = 'aggregator-vegetable-price-subscriptions-updated';
export const MAX_PRICE_ALERTS_PER_MESSAGE = 5;
export const MAX_STAR_CODES_PER_PRICE_ALERT = 3;

function createId(): string {
  try {
    if (typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function') return crypto.randomUUID();
  } catch { /* use the timestamp fallback below */ }
  return `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 10)}`;
}

function sanitizeSubscription(value: unknown): AggregatorVegetablePriceSubscription | null {
  if (!value || typeof value !== 'object' || Array.isArray(value)) return null;
  const raw = value as Record<string, unknown>;
  if (typeof raw.id !== 'string' || !raw.id.trim()) return null;
  const crop = typeof raw.crop === 'string' ? raw.crop.trim() : '';
  if (!Object.prototype.hasOwnProperty.call(CROP_PRICE_RANGES, crop)) return null;
  // Old subscriptions had no target. Default to the maximum for this crop.
  const target = raw.target ?? CROP_PRICE_RANGES[crop][1];
  if (typeof target !== 'number' || !Number.isInteger(target) || !isValidCropPrice(crop, target)) return null;
  const result: AggregatorVegetablePriceSubscription = { id: raw.id.slice(0, 96), crop, target };
  if (Array.isArray(raw.otherWindows)) {
    result.otherWindows = raw.otherWindows.filter(key => typeof key === 'string' && key.length <= 32).slice(0, 8);
  }
  if (typeof raw.lastNotifiedWindow === 'string' && raw.lastNotifiedWindow.length <= 32) result.lastNotifiedWindow = raw.lastNotifiedWindow;
  if (typeof raw.lastNotifiedPrice === 'number' && Number.isFinite(raw.lastNotifiedPrice) && raw.lastNotifiedPrice >= 0) {
    result.lastNotifiedPrice = raw.lastNotifiedPrice;
    if (result.lastNotifiedWindow && typeof raw.pendingRequestId === 'string' && raw.pendingRequestId.length <= 64) {
      result.pendingRequestId = raw.pendingRequestId;
    }
  }
  return result;
}

export function sanitizeAggregatorVegetablePriceSubscriptions(value: unknown): AggregatorVegetablePriceSubscription[] {
  if (!Array.isArray(value)) return [];
  const seenIds = new Set<string>();
  const seenScopes = new Set<string>();
  const result: AggregatorVegetablePriceSubscription[] = [];
  for (const candidate of value) {
    const subscription = sanitizeSubscription(candidate);
    if (!subscription || seenIds.has(subscription.id)) continue;
    const scopeKey = subscription.crop;
    if (seenScopes.has(scopeKey)) continue;
    seenIds.add(subscription.id);
    seenScopes.add(scopeKey);
    result.push(subscription);
  }
  return result;
}

export function loadAggregatorVegetablePriceSubscriptions(): AggregatorVegetablePriceSubscription[] {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    return raw ? sanitizeAggregatorVegetablePriceSubscriptions(JSON.parse(raw)) : [];
  } catch {
    return [];
  }
}

export function saveAggregatorVegetablePriceSubscriptions(subscriptions: readonly AggregatorVegetablePriceSubscription[]): boolean {
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(sanitizeAggregatorVegetablePriceSubscriptions(subscriptions)));
    if (typeof window !== 'undefined') window.dispatchEvent(new Event(AGGREGATOR_VEGETABLE_PRICE_SUBSCRIPTIONS_UPDATED));
    return true;
  } catch {
    return false;
  }
}

const settlement = subscriptionSettlement();
export const retryVegetablePriceSettlement = settlement.flush;

function sourceWindow(key: string, source: AggregatorFetchRequest['source'] = 'cn') {
  return source === 'cn' ? key : `${key}:${source}`;
}

function notified(item: AggregatorVegetablePriceSubscription, key: string) {
  return (item.lastNotifiedWindow === key && (item.lastNotifiedPrice ?? 0) >= item.target)
    || item.otherWindows?.includes(key);
}

/** Reserve the market window before handing the notification to the host. */
export async function persistVegetablePriceDispatch(
  batch: readonly AggregatorVegetablePriceAlert[],
  requestId: string,
  send: () => Promise<SubscriptionResult>,
  currentBatch: () => boolean = () => true,
): Promise<SubscriptionResult> {
  if (!settlement.flush()) return false;
  const current = loadAggregatorVegetablePriceSubscriptions();
  const pending = selectAggregatorVegetablePriceAlertBatch(batch, current, batch.length).batch;
  if (pending.length !== batch.length) return false;
  const byId = new Map(pending.map(alert => [alert.subscription.id, alert]));
  const marked = current.map(item => {
    const alert = byId.get(item.id);
    if (!alert) return item;
    // Different regions can be in different local periods at the same instant.
    const latest = new Map<string, string>();
    for (const key of [alert.windowKey, item.lastNotifiedWindow, ...(item.otherWindows ?? [])]) {
      if (!key) continue;
      const region = key.split(':')[1] ?? 'cn';
      if (!latest.has(region)) latest.set(region, key);
    }
    const otherWindows = [...latest.values()].slice(1);
    return { ...item, otherWindows, lastNotifiedWindow: alert.windowKey,
      lastNotifiedPrice: alert.price, pendingRequestId: requestId };
  });
  const previous = new Map(current.map(item => [item.id, item]));
  return settlement.dispatch(currentBatch, () => saveAggregatorVegetablePriceSubscriptions(marked), send, accepted => {
    const settled = loadAggregatorVegetablePriceSubscriptions().map(item => {
      if (item.pendingRequestId !== requestId) return item;
      if (!accepted) return previous.get(item.id) ?? item;
      return { ...item, pendingRequestId: undefined };
    });
    return saveAggregatorVegetablePriceSubscriptions(settled);
  });
}

export type AddVegetablePriceSubscriptionResult = {
  subscriptions: AggregatorVegetablePriceSubscription[];
  status: 'added' | 'duplicate' | 'invalid';
};

export function addAggregatorVegetablePriceSubscription(
  subscriptions: readonly AggregatorVegetablePriceSubscription[],
  crop: string,
  target?: number,
): AddVegetablePriceSubscriptionResult {
  const current = sanitizeAggregatorVegetablePriceSubscriptions(subscriptions);
  const cleanCrop = crop.trim();
  if (!Object.prototype.hasOwnProperty.call(CROP_PRICE_RANGES, cleanCrop)) return { subscriptions: current, status: 'invalid' };
  const price = target ?? CROP_PRICE_RANGES[cleanCrop][1];
  if (!Number.isInteger(price) || !isValidCropPrice(cleanCrop, price)) return { subscriptions: current, status: 'invalid' };
  if (current.some((item) => item.crop === cleanCrop)) return { subscriptions: current, status: 'duplicate' };
  return { subscriptions: [{ id: createId(), crop: cleanCrop, target: price }, ...current], status: 'added' };
}

export function removeAggregatorVegetablePriceSubscription(
  subscriptions: readonly AggregatorVegetablePriceSubscription[],
  id: string,
): AggregatorVegetablePriceSubscription[] {
  return sanitizeAggregatorVegetablePriceSubscriptions(subscriptions).filter((item) => item.id !== id);
}

function itemStarCode(item: AggregatorItem): string {
  return normalizeAlertStarCode(pickItemStarCode(item));
}

interface PriceObservation { crop: string; price: number; starCode: string }

function getPriceObservations(items: readonly AggregatorItem[]): PriceObservation[] {
  const result: PriceObservation[] = [];
  for (const item of items) {
    const status = String(item.status ?? 'active').trim().toLocaleLowerCase().replace(/[\s-]+/g, '_');
    if (['closed', 'fulfilled', 'sold_out', 'sold', 'completed'].includes(status)) continue;
    const parsed = parseCropsData(item.crops_data);
    if (!parsed.length && typeof item.related_name === 'string' && Number.isFinite(Number(item.related_value))) {
      parsed.push({ crop: item.related_name, price: Number(item.related_value) });
    }
    const code = itemStarCode(item);
    for (const entry of parsed) {
      if (entry.crop && isValidCropPrice(entry.crop, entry.price)) result.push({ crop: entry.crop, price: entry.price, starCode: code });
    }
  }
  return result;
}

export function findAggregatorVegetablePriceAlerts(
  subscriptions: readonly AggregatorVegetablePriceSubscription[],
  items: readonly AggregatorItem[],
  now = Date.now(),
  source: AggregatorFetchRequest['source'] = 'cn',
): AggregatorVegetablePriceAlert[] {
  const key = aggregatorWindowKey('vegetable_prices', now, source);
  const windowKey = sourceWindow(key, source);
  const observations = getPriceObservations(items);
  const alerts: AggregatorVegetablePriceAlert[] = [];
  for (const subscription of sanitizeAggregatorVegetablePriceSubscriptions(subscriptions)) {
    const matching = observations.filter(entry => entry.crop === subscription.crop);
    if (!matching.length) continue;
    const price = Math.max(...matching.map((entry) => entry.price));
    if (price < subscription.target || notified(subscription, windowKey)) continue;
    const highest = matching.filter((entry) => entry.price === price);
    alerts.push({
      subscription,
      windowKey,
      price,
      crops: [...new Set(highest.map((entry) => entry.crop))].sort((left, right) => left.localeCompare(right, uiLanguage())),
      starCodes: [...new Set(highest.map((entry) => entry.starCode).filter(Boolean))].slice(0, MAX_STAR_CODES_PER_PRICE_ALERT),
    });
  }
  return alerts;
}

export function selectAggregatorVegetablePriceAlertBatch(
  alerts: readonly AggregatorVegetablePriceAlert[],
  subscriptions: readonly AggregatorVegetablePriceSubscription[],
  limit = MAX_PRICE_ALERTS_PER_MESSAGE,
): { batch: AggregatorVegetablePriceAlert[]; hasMore: boolean } {
  const currentById = new Map(
    sanitizeAggregatorVegetablePriceSubscriptions(subscriptions).map((subscription) => [subscription.id, subscription]),
  );
  const pending = alerts.filter((alert) => {
    const current = currentById.get(alert.subscription.id);
    return current && current.crop === alert.subscription.crop && current.target === alert.subscription.target
      && alert.price >= current.target && !notified(current, alert.windowKey);
  });
  const batchSize = Math.max(0, Math.floor(limit));
  return { batch: pending.slice(0, batchSize), hasMore: pending.length > batchSize };
}

export interface VegetablePriceFetchResult {
  truncated?: boolean;
  items: AggregatorItem[];
  stale?: boolean;
  windowKey?: string;
}

export interface DispatchVegetablePriceSubscriptionsResult {
  delivered: AggregatorVegetablePriceAlert[];
  hadFailures: boolean;
  hasMore: boolean;
  sendFailed: boolean;
  unconfirmed?: boolean;
}

export async function dispatchAggregatorVegetablePriceSubscriptions(
  subscriptions: readonly AggregatorVegetablePriceSubscription[],
  checkedAt: number,
  fetchItems: (crop?: string) => Promise<VegetablePriceFetchResult>,
  sendAlert: (content: string, batch: readonly AggregatorVegetablePriceAlert[]) => Promise<SubscriptionResult>,
  formatAlerts: (alerts: readonly AggregatorVegetablePriceAlert[]) => string,
  getLatestSubscriptions: () => readonly AggregatorVegetablePriceSubscription[],
  options: {
    isActive?: () => boolean;
    source?: AggregatorFetchRequest['source'];
    onFetchError?: (error: unknown) => void;
    limit?: number;
  } = {},
): Promise<DispatchVegetablePriceSubscriptionsResult> {
  const isActive = options.isActive ?? (() => true);
  const expectedWindowKey = aggregatorWindowKey('vegetable_prices', checkedAt, options.source);
  const windowKey = sourceWindow(expectedWindowKey, options.source);
  const pending = sanitizeAggregatorVegetablePriceSubscriptions(subscriptions).filter(item => !notified(item, windowKey));
  const empty = { delivered: [], hadFailures: false, hasMore: false, sendFailed: false };
  if (!isActive() || !pending.length) return empty;
  let response: VegetablePriceFetchResult;
  try {
    response = await fetchItems();
  } catch (error) {
    options.onFetchError?.(error);
    return { ...empty, hadFailures: true };
  }
  if (!isActive()) return empty;
  if (response.stale || response.windowKey !== expectedWindowKey) return { ...empty, hadFailures: true };
  const alerts = findAggregatorVegetablePriceAlerts(pending, response.items, checkedAt, options.source);
  let hadFailures = false;
  // A capped market-wide scan can miss lower-priced crops entirely.
  if (response.truncated && (!options.source || options.source === 'cn')) {
    const covered = new Set(alerts.map(alert => alert.subscription.crop));
    for (const subscription of pending) {
      if (covered.has(subscription.crop)) continue;
      if (!isActive()) return empty;
      try {
        const top = await fetchItems(subscription.crop);
        if (top.stale || top.windowKey !== expectedWindowKey) {
          hadFailures = true;
          continue;
        }
        alerts.push(...findAggregatorVegetablePriceAlerts([subscription], top.items, checkedAt, options.source));
      } catch (error) {
        options.onFetchError?.(error);
        hadFailures = true;
      }
    }
    if (!isActive()) return empty;
  }
  const { batch, hasMore } = selectAggregatorVegetablePriceAlertBatch(
    alerts,
    getLatestSubscriptions(),
    options.limit ?? MAX_PRICE_ALERTS_PER_MESSAGE,
  );
  if (!batch.length) {
    return { delivered: [], hadFailures, hasMore: false, sendFailed: false };
  }

  // Once handed to the host, an accepted price must be saved even if the view unmounts.
  const delivered = await sendAlert(formatAlerts(batch), batch);
  if (!delivered) {
    return { delivered: [], hadFailures, hasMore: true, sendFailed: true };
  }
  if (delivered === 'unconfirmed') {
    return { delivered: [], hadFailures, hasMore, sendFailed: false, unconfirmed: true };
  }
  return { delivered: batch, hadFailures, hasMore, sendFailed: false };
}

export interface VegetablePriceAlertLabels {
  targetReached: string;
  price: string;
  starCodes: string;
  noStarCodes: string;
  currency: string;
  formatCropName?: (crop: string) => string;
  listSeparator?: string;
}

export function buildAggregatorVegetablePriceAlertText(
  alerts: readonly AggregatorVegetablePriceAlert[],
  labels: VegetablePriceAlertLabels,
): string {
  const formatCrop = labels.formatCropName ?? ((name: string) => name);
  const sep = labels.listSeparator ?? '、';
  return alerts.slice(0, MAX_PRICE_ALERTS_PER_MESSAGE).map((alert) => {
    const scope = formatCrop(alert.subscription.crop);
    const starCodes = alert.starCodes.slice(0, MAX_STAR_CODES_PER_PRICE_ALERT);
    const codeLine = starCodes.length ? `${labels.starCodes}：${starCodes.join(sep)}` : labels.noStarCodes;
    return `${scope} · ${labels.targetReached}：${labels.price} ${alert.price} ${labels.currency}\n${codeLine}`;
  }).join('\n\n');
}
