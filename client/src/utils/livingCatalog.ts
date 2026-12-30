/**
 * 家具图鉴和服饰图鉴共用的资料读取、名字翻译和筛选。
 *
 * 资料由 scripts/sync_living_catalog.py 生成（furniture.json、clothing.json），里面的分类、颜色、套组、
 * 来源都是中文，其他语言的说法在 locales/living.json。两边各自的入口见 furnitureCatalog.ts、
 * clothingCatalog.ts：分开是为了各页只加载自己的资料，以后各自的功能也加在自己那边。
 */
import { livingLabel } from '@/i18n/catalogLabels';
import { marketItemName } from '@/components/aggregator/aggregatorLocale';
import { craftProfit } from './craftProfit';
import { localizedPackName, matchesHandbookQuery, matchesProgress } from './handbook';
import { giftTagItems } from './handbookGiftTags';
import { neighborById } from './handbookNeighbors';
import { GIFT_REACTIONS, matchesGiftFilter, type GiftReaction, type NeighborGiftFilter } from './neighborGifts';

export type LivingCatalogId = 'furniture' | 'clothing';

export interface LivingItem {
  id: number;
  name: string;
  kind: string;
  /** 更细的种类，例如「单人床」；只有家具有 */
  sub?: string;
  /** 1 普通、2 优质、3 珍稀、4 特等、5 奇迹 */
  quality: number;
  /** 占地，宽 × 深（格） */
  size?: number[];
  colors?: string[];
  materials?: string[];
  styles?: string[];
  set?: string;
  dye?: boolean;
  /** 卖给商店的价格（碎钱） */
  sell?: number;
  /** 格连商店的价格（碎钱） */
  glenn?: number;
  /** 别处的价格，货币见 currency */
  price?: number;
  currency?: string;
  /** 制作材料：材料 id（还没有编号的新材料用名字）→ 个数 */
  craft?: Record<string, number>;
  sources?: string[];
}

export interface LivingCatalogData {
  kinds: Record<string, { name: string; group?: string }>;
  sets: string[];
  materials?: Record<string, string>;
  items: LivingItem[];
}

/** 一组分类：家具按资料里的大类，服饰按 clothingCatalog.ts 里定的 */
export interface LivingGroup {
  id: string;
  kinds: readonly string[];
}

export interface LivingCatalog {
  id: LivingCatalogId;
  items: readonly LivingItem[];
  byId: ReadonlyMap<string, LivingItem>;
  ids: ReadonlySet<string>;
  groups: readonly LivingGroup[];
  kindName: (kind: string) => string;
  /** 有物品的套组，按资料里的顺序 */
  sets: ReadonlyMap<string, readonly LivingItem[]>;
  materialName: (material: string) => string;
  /** 本机存收集状态用的键 */
  progressKey: string;
}

/** 怎么获得：自己做、格连商店，其余是资料里的来源原文；都没有时是「来源未知」 */
export const CRAFT_WAY = 'craft';
export const GLENN_WAY = 'glenn';
export const UNKNOWN_WAY = 'unknown';

export function livingWays(item: LivingItem): string[] {
  const ways = [
    ...(item.craft ? [CRAFT_WAY] : []),
    ...(item.glenn !== undefined ? [GLENN_WAY] : []),
    ...(item.sources ?? []),
  ];
  return ways.length ? ways : [UNKNOWN_WAY];
}

export function createLivingCatalog(id: LivingCatalogId, data: LivingCatalogData, groups: readonly LivingGroup[]): LivingCatalog {
  // 默认顺序：先按大类（和页面上的大类按钮一致），同一类里按游戏的编号
  const groupOrder = new Map(groups.flatMap((group, index) => group.kinds.map((kind) => [kind, index] as const)));
  const items = [...data.items].sort((a, b) =>
    (groupOrder.get(a.kind) ?? groups.length) - (groupOrder.get(b.kind) ?? groups.length) || a.id - b.id);
  const byId = new Map(items.map((item) => [String(item.id), item]));
  const sets = new Map<string, LivingItem[]>(data.sets.map((name) => [name, []]));
  for (const item of items) if (item.set) sets.get(item.set)?.push(item);
  for (const [name, items] of sets) if (!items.length) sets.delete(name);
  return {
    id,
    items,
    byId,
    ids: new Set(byId.keys()),
    groups,
    kindName: (kind) => data.kinds[kind]?.name ?? kind,
    sets,
    materialName: (material) => data.materials?.[material] ?? material,
    progressKey: `arrowpetit-${id}-owned-v1`,
  };
}

export { livingLabel };

/** 物品名：少数没有市场译名的（工具外观、肤色）在标签包里 */
export function livingItemName(item: Pick<LivingItem, 'name'>, language: string): string {
  const label = livingLabel(item.name, language);
  return label !== item.name ? label : marketItemName(item.name, language);
}

export function livingMaterialName(name: string, language: string): string {
  return localizedPackName(name, language) ?? marketItemName(name, language);
}

export type LivingSort = 'default' | 'missingFirst' | 'qualityDesc' | 'priceAsc' | 'profitDesc';

/** 这份图鉴能用的排序：都不能自己做的（服饰）没有制作收益 */
export function livingSorts(catalog: LivingCatalog): LivingSort[] {
  const profit = catalog.items.some((item) => item.craft) ? ['profitDesc' as const] : [];
  return ['default', 'missingFirst', 'qualityDesc', 'priceAsc', ...profit];
}

export interface LivingFilters {
  query: string;
  group: string;
  kind: string;
  set: string;
  way: string;
  color: string;
  style: string;
  quality: string;
  /** 「bag」是背包里有 */
  progress: 'all' | 'missing' | 'owned' | 'bag';
  sortBy: LivingSort;
}

export const ANY = 'any';

export const DEFAULT_LIVING_FILTERS: LivingFilters = {
  query: '', group: ANY, kind: ANY, set: ANY, way: ANY, color: ANY, style: ANY, quality: ANY, progress: 'all', sortBy: 'default',
};

/** 每位友邻、每种反应对应的礼物标签和点名的物品 */
const giftRules = new Map<string, Map<GiftReaction, { tags: Set<string>; names: Set<string> }>>();

function rulesOf(neighborId: string) {
  const known = giftRules.get(neighborId);
  if (known) return known;
  const gifts = neighborById.get(neighborId)?.gifts;
  const rules = new Map(GIFT_REACTIONS.map((reaction) => {
    const listed = gifts?.[reaction] ?? [];
    const tags = listed.filter((gift) => gift.kind === 'tag').map((gift) => gift.name.replace(/^#/, ''));
    return [reaction, {
      tags: new Set(tags),
      // 标签的物品清单（BWIKI 玩家整理）补上资料里没有对应属性的，例如「连衣裙」「眼镜」
      names: new Set([
        ...listed.filter((gift) => gift.kind !== 'tag').map((gift) => gift.name),
        ...tags.flatMap((tag) => giftTagItems(tag)?.items ?? []),
      ]),
    }];
  }));
  giftRules.set(neighborId, rules);
  return rules;
}

/** 这位友邻收到这件物品的反应：颜色、材质、风格、种类和对方的礼物标签相同，或者直接点了名 */
export function livingGiftReactions(catalog: LivingCatalog, item: LivingItem, neighborId: string): GiftReaction[] {
  const traits = [
    ...(item.colors ?? []), ...(item.materials ?? []), ...(item.styles ?? []), ...(item.sub ? [item.sub] : []),
    catalog.kindName(item.kind),
  ];
  const rules = rulesOf(neighborId);
  return GIFT_REACTIONS.filter((reaction) => {
    const rule = rules.get(reaction);
    return rule !== undefined && (rule.names.has(item.name) || traits.some((trait) => rule.tags.has(trait)));
  });
}

/** 各处的货币不一样，比不了；只按碎钱排，没有碎钱价的放最后 */
const coins = (item: LivingItem) => item.glenn ?? Number.POSITIVE_INFINITY;

/** 做一件多得多少碎钱；算不出的放最后 */
function profit(item: LivingItem): number {
  const crafted = craftProfit(item);
  return crafted ? crafted.sell - crafted.materials : Number.NEGATIVE_INFINITY;
}

export function filterLiving(
  catalog: LivingCatalog,
  filters: LivingFilters,
  owned: ReadonlySet<string>,
  language: string,
  gifts: NeighborGiftFilter,
  bag: Readonly<Record<string, unknown>> = {},
): LivingItem[] {
  const kinds = filters.group === ANY ? null : new Set(catalog.groups.find((group) => group.id === filters.group)?.kinds);
  const query = filters.query.trim();
  const found = catalog.items.filter((item) =>
    (!kinds || kinds.has(item.kind))
    && (filters.kind === ANY || item.kind === filters.kind)
    && (filters.set === ANY || item.set === filters.set)
    && (filters.way === ANY || livingWays(item).includes(filters.way))
    && (filters.color === ANY || (item.colors?.includes(filters.color) ?? false))
    && (filters.style === ANY || (item.styles?.includes(filters.style) ?? false))
    && (filters.quality === ANY || item.quality === Number(filters.quality))
    && (filters.progress === 'bag' ? String(item.id) in bag : matchesProgress(filters.progress, owned.has(String(item.id))))
    && matchesGiftFilter(gifts, (neighborId) => livingGiftReactions(catalog, item, neighborId))
    && (!query || matchesHandbookQuery(
      query, item.name, livingItemName(item, language), item.set, item.set && livingLabel(item.set, language), item.sub,
      item.sub && livingLabel(item.sub, language),
    )));
  switch (filters.sortBy) {
    case 'missingFirst':
      return found.sort((a, b) => Number(owned.has(String(a.id))) - Number(owned.has(String(b.id))));
    case 'qualityDesc':
      return found.sort((a, b) => b.quality - a.quality);
    case 'priceAsc':
      return found.sort((a, b) => (coins(a) === coins(b) ? 0 : coins(a) - coins(b)));
    case 'profitDesc':
      return found.sort((a, b) => (profit(a) === profit(b) ? 0 : profit(b) - profit(a)));
    default:
      return found;
  }
}

/** 下拉框里的选项：这一批物品里出现过的值和件数，按件数从多到少 */
export function countLiving(items: readonly LivingItem[], valuesOf: (item: LivingItem) => readonly string[]): [string, number][] {
  const counts = new Map<string, number>();
  for (const item of items) for (const value of valuesOf(item)) counts.set(value, (counts.get(value) ?? 0) + 1);
  return [...counts].sort((a, b) => b[1] - a[1]);
}
