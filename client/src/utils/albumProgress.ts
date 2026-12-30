import i18n, { uiLanguage } from '@/i18n';
import { dispatchWorkbenchProgressReload } from '@/hooks/useSaveWorkbenchProgress';
import { creatureById, creatures, findFishCreatureId } from './handbookCreatures';
import { FISH_TRAD_TO_SIMP } from './fishRarity';
import { CROP_CATALOG } from './cropPlantingData';
import { CUISINE_RECIPES, getRecipeName, LEGACY_RECIPE_ID_MAP } from './cuisineRecipes';
import { flowerTargets } from './handbookFlowers';
import { flowerKey, getAllBaseFlowerKeys, getFlowerIconName } from './flowerHybrid';
import { getFlowerDisplayName } from './flowerLabels';
import { handbookName, localizedItemName, readKnownProgress } from './handbook';
import { getMaterialByName } from './materialPrices';
import type { LivingCatalog, LivingCatalogId } from './livingCatalog';

export const CREATURE_TABS = ['fish', 'land', 'star'] as const;
export type CreatureTab = (typeof CREATURE_TABS)[number];
const CREATURE_KINDS = { fish: 'fish', land: 'insect', star: 'shore' } as const;
/** 家具和服饰的页签，名字和 agent 的 next/l2/album.py 一致 */
export const FURNITURE_TABS = [
  'furniture-living', 'furniture-functional', 'furniture-interior', 'furniture-decor', 'furniture-plants',
  'furniture-outdoor', 'furniture-other',
] as const;
export const CLOTHING_TABS = [
  'clothing-one-pieces', 'clothing-tops', 'clothing-bottoms', 'clothing-socks', 'clothing-shoes',
  'clothing-accessories', 'clothing-hair', 'clothing-brows', 'clothing-eyes', 'clothing-tools',
] as const;
export type AlbumTab = CreatureTab | 'crop' | 'flower' | 'dishes'
  | (typeof FURNITURE_TABS)[number] | (typeof CLOTHING_TABS)[number];
export type AlbumSectionKey = 'creature' | 'plant' | 'dishes' | LivingCatalogId;
/** 每个页签读到的已收集物品 */
export type AlbumResults = Partial<Record<AlbumTab, {
  /** 标题里写的已收集数 */
  count: number;
  names: string[];
  /** 标题里写的总数；旧报告没有 */
  total?: number;
  /** 只是玩家从中断的扫描里挑的几个名字，不是整页读到的 */
  picked?: true;
}>>;

export const ALBUM_SECTIONS: readonly { key: AlbumSectionKey; tabs: readonly AlbumTab[] }[] = [
  { key: 'creature', tabs: CREATURE_TABS },
  { key: 'plant', tabs: ['crop', 'flower'] },
  { key: 'dishes', tabs: ['dishes'] },
  { key: 'furniture', tabs: FURNITURE_TABS },
  { key: 'clothing', tabs: CLOTHING_TABS },
];
export const ALBUM_TABS: readonly AlbumTab[] = ALBUM_SECTIONS.flatMap(({ tabs }) => tabs);

/** 页签属于家具还是服饰；其他分类为 null */
export function livingSectionOf(tab: AlbumTab): LivingCatalogId | null {
  if (tab.startsWith('furniture-')) return 'furniture';
  return tab.startsWith('clothing-') ? 'clothing' : null;
}

// 两份物品表和它们的译名比较大，同步到它们时才加载（loadLivingNames）
const livingCatalogs = new Map<LivingCatalogId, LivingCatalog>();
let livingItemName: typeof import('./livingCatalog').livingItemName | null = null;

/** 按扫描结果加载要用的物品表；规划同步和核对名字之前调用 */
export async function loadLivingNames(results: AlbumResults | null | undefined): Promise<void> {
  await loadLivingCatalogs((Object.keys(results ?? {}) as AlbumTab[]).map(livingSectionOf));
}

export async function loadLivingCatalogs(sections: readonly (LivingCatalogId | null)[]): Promise<void> {
  const needed = new Set(sections);
  if (needed.has('furniture') || needed.has('clothing')) livingItemName ??= (await import('./livingCatalog')).livingItemName;
  if (needed.has('furniture') && !livingCatalogs.has('furniture')) {
    livingCatalogs.set('furniture', (await import('./furnitureCatalog')).furnitureCatalog);
  }
  if (needed.has('clothing') && !livingCatalogs.has('clothing')) {
    livingCatalogs.set('clothing', (await import('./clothingCatalog')).clothingCatalog);
  }
}

type Id = number | string;

/** 默认同步的页签：生物、植物、菜肴 */
const DEFAULT_TABS: readonly AlbumTab[] = ALBUM_TABS.filter((tab) => livingSectionOf(tab) === null);

export interface AlbumSuggestion {
  tab: AlbumTab;
  index: number;
  raw: string;
  candidates: string[];
}

export interface AlbumTabSummary {
  tab: AlbumTab;
  matched: number;
  expected: number;
  unmatched: string[];
  suggestions: AlbumSuggestion[];
  blankCount: number;
}

/** 菜品收集按账号存在料理记录里，由料理记录 store 提供读写；值是菜谱 id 数组的 JSON */
export interface DishProgressStorage {
  /** 知道的每个账号现在标着哪些菜，值和 `getItem` 的一样；有一个读不到就 reject */
  marks?: () => Promise<ReadonlyMap<string, string | null>>;
  /** 客户端认不认识这个账号：是当前的，或者有它的记录。读不到时算不认识 */
  knows?: (account: string) => Promise<boolean>;
  /** 读写前调用：打开这个账号的记录并读到最新的，null 是游戏当前账号。返回打开的账号，读不到时为 null */
  prepare?: (account: string | null) => Promise<string | null>;
  getItem: (key: string) => string | null;
  /** 写入菜品收集；返回 Promise 时等它写完，写盘失败时 reject */
  setItem: (key: string, value: string) => void | Promise<void>;
}

/**
 * 有这个键时，生物的收集记录是扫描背包新建的，只有当时背包里有的：没标的不等于没收集。料理的库存扫描会排除没标的鱼，
 * 所以这份记录不给它。万象收藏一次把水生和海岸都读全了，没标的才是没收集，这时去掉
 */
const CREATURES_FROM_BAG_KEY = 'arrowpetit-creature-from-bag-v1';

/** 菜品收集组的键沿用旧的 localStorage 键名，但读写走 DishProgressStorage */
const DISH_PROGRESS_KEY = 'arrowpetit-cuisine-owned-v1';
let dishStorage: DishProgressStorage | null = null;

export function setDishProgressStorage(storage: DishProgressStorage | null): void {
  dishStorage = storage;
}

function readAlbumProgress(key: string): string | null {
  if (key === DISH_PROGRESS_KEY) return dishStorage?.getItem(key) ?? null;
  return localStorage.getItem(key);
}

/** 见 `DishProgressStorage.prepare` */
export async function prepareDishProgress(account: string | null): Promise<string | null> {
  return (await dishStorage?.prepare?.(account)) ?? null;
}

/** 见 `DishProgressStorage.marks` */
export async function readDishMarks(): Promise<ReadonlyMap<string, string | null>> {
  return (await dishStorage?.marks?.()) ?? new Map();
}

/** 见 `DishProgressStorage.knows` */
export async function knowsDishAccount(account: string): Promise<boolean> {
  return (await dishStorage?.knows?.(account)) ?? false;
}

/** 收集标记分成的几组。菜品（cuisine）每个账号各记各的，其余的存在这台设备上，几个账号共用 */
export type AlbumGroup = 'creature' | 'crop' | 'flower' | 'cuisine' | LivingCatalogId;

/** 可以拿来问要不要取消的标记（`albumMarks.ts`）。没有给的组只补充 */
export type AlbumMarks = ReadonlyMap<AlbumGroup, ReadonlySet<Id>>;

export interface AlbumStorageChange {
  group: AlbumGroup;
  /** 要补上的：读到了、还没标的 */
  add: Id[];
  /** 这一类整个读全了，见 `withAdded` */
  settled: boolean;
}

/** 本机标着已收集，而游戏里那一类整个读全了、没有这些。名字用客户端的语言 */
export interface AlbumStale {
  group: AlbumGroup;
  ids: Id[];
  names: string[];
}

/** 读全了的几页，写的总数却比图鉴少：图鉴里有的东西这里没有，说不准哪些标记该取消 */
export interface AlbumUncovered {
  group: AlbumGroup;
  tabs: readonly AlbumTab[];
  total: number;
  known: number;
}

export interface AlbumSyncPlan {
  /** 要补上的 */
  changes: AlbumStorageChange[];
  /** 该取消的，问过再取消（`unmarkStale`） */
  stale: AlbumStale[];
  /** 有标记说不准该不该取消的几页 */
  uncovered: AlbumUncovered[];
  summaries: AlbumTabSummary[];
  completedTabs: AlbumTab[];
  /** 其中整个读全了的（`ResolvedTab.whole`） */
  wholeTabs: AlbumTab[];
  totalMatched: number;
  totalAdded: number;
  totalUnmatched: number;
  totalShortfall: number;
  totalMissing: number;
  partial: boolean;
}

const OCR_ALIASES = new Map<string, string>([
  ['彩石螃皱', '彩石鳑鲏'],
  ['彩石鳑皱', '彩石鳑鲏'],
  ['彩石旁鲏', '彩石鳑鲏'],
  ['彩虹鱵', '彩虹鱥'],
  ['彩虹鱼', '彩虹鱥'],
  ['黄金突额隆头鱼', '金黄突额隆头鱼'],
  ['梦幻蒜蓉海鲜咖哩', '梦幻蒜蓉海鲜咖'],
  // 不是读错：游戏里叫「三角簇眉」，图鉴资料里少一个字
  ['三角簇眉', '三角眉'],
]);

// Only character variants found in album names.
const ALBUM_TRAD_TO_SIMP: Readonly<Record<string, string>> = {
  ...FISH_TRAD_TO_SIMP,
  叢: '丛', 絲: '丝', 兩: '两', 豐: '丰', 鄉: '乡', 亞: '亚', 優: '优', 偽: '伪',
  蘭: '兰', 軍: '军', 沖: '冲', 涼: '凉', 鳳: '凤', 擊: '击', 劍: '剑', 醫: '医',
  葉: '叶', 號: '号', 園: '园', 殼: '壳', 壺: '壶', 夾: '夹', 婦: '妇', 宮: '宫',
  寬: '宽', 對: '对', 壽: '寿', 層: '层', 巖: '岩', 慶: '庆', 異: '异', 報: '报',
  擁: '拥', 撻: '挞', 撈: '捞', 搖: '摇', 斕: '斓', 斷: '断', 無: '无', 時: '时',
  曉: '晓', 機: '机', 雜: '杂', 極: '极', 槍: '枪', 樹: '树', 夢: '梦', 檳: '槟',
  氣: '气', 漢: '汉', 湯: '汤', 溝: '沟', 潔: '洁', 濃: '浓', 滿: '满', 漿: '浆',
  靈: '灵', 燦: '灿', 燉: '炖', 熗: '炝', 熾: '炽', 爛: '烂', 燒: '烧', 燴: '烩',
  愛: '爱', 牽: '牵', 獨: '独', 貍: '狸', 貓: '猫', 環: '环', 畫: '画', 暢: '畅',
  盤: '盘', 碩: '硕', 禮: '礼', 禿: '秃', 種: '种', 篤: '笃', 筍: '笋', 紗: '纱',
  細: '细', 絨: '绒', 絢: '绚', 絳: '绛', 繡: '绣', 綺: '绮', 緋: '绯', 維: '维',
  綿: '绵', 綠: '绿', 緣: '缘', 網: '网', 膽: '胆', 勝: '胜', 脈: '脉', 腳: '脚',
  艷: '艳', 莧: '苋', 蘋: '苹', 薈: '荟', 蕁: '荨', 蓮: '莲', 獲: '获', 蘿: '萝',
  螢: '萤', 營: '营', 薩: '萨', 蔥: '葱', 蟲: '虫', 蝦: '虾', 蟻: '蚁', 蠶: '蚕',
  蟶: '蛏', 蛺: '蛱', 蝸: '蜗', 貝: '贝', 賽: '赛', 轟: '轰', 輻: '辐', 過: '过',
  跡: '迹', 醬: '酱', 釀: '酿', 鈴: '铃', 鋪: '铺', 鍋: '锅', 鋸: '锯', 鍬: '锹',
  長: '长', 陸: '陆', 雛: '雏', 霧: '雾', 靚: '靓', 頂: '顶', 頸: '颈', 顏: '颜',
  風: '风', 飯: '饭', 飲: '饮', 餃: '饺', 餅: '饼', 駐: '驻', 髏: '髅', 鮑: '鲍',
  鮮: '鲜', 鳥: '鸟', 鵝: '鹅', 鶴: '鹤', 鷹: '鹰', 麥: '麦', 龜: '龟', 麵: '面',
  蔔: '卜', 穀: '谷', 捲: '卷', 醃: '腌', 鬆: '松', 蹟: '迹', 鯗: '鲞', 遊: '游',
  // 看起来几乎一样、经常认错的字：「向日葵」「假日」系列，「嘭嘭」系列；鬓只有一件
  曰: '日', 膨: '嘭', 鬢: '鬓', 帯: '带',
  餘: '余', 薑: '姜', 乾: '干', 祕: '秘', 後: '后', 醜: '丑', 穫: '获',
};

function foldVariants(name: string): string {
  return Array.from(name, (ch) => ALBUM_TRAD_TO_SIMP[ch] ?? ch).join('');
}

function normalizeName(raw: string): string {
  return raw
    .normalize('NFKC')
    .replace(/[\s·・\-－_'"“”‘’()（）[\]【】]+/g, '')
    .trim();
}

/** True when `a` and `b` differ by at most 1 edit (insert, delete, or substitute) by Unicode code points. */
function isEditDistanceOne(a: string, b: string): boolean {
  const charsA = [...a];
  const charsB = [...b];
  const la = charsA.length;
  const lb = charsB.length;
  if (Math.abs(la - lb) > 1) return false;
  if (la === lb) {
    let diffs = 0;
    for (let i = 0; i < la; i++) {
      if (charsA[i] !== charsB[i] && ++diffs > 1) return false;
    }
    return diffs === 1;
  }
  const shorter = la < lb ? charsA : charsB;
  const longer = la < lb ? charsB : charsA;
  let i = 0;
  let j = 0;
  let skipped = false;
  while (i < shorter.length && j < longer.length) {
    if (shorter[i] === longer[j]) {
      i++;
      j++;
    } else if (skipped) {
      return false;
    } else {
      skipped = true;
      j++;
    }
  }
  return true;
}

/** Suggestions never resolve an ID. A user choice must go through the normal planner again. */
function suggestNames(
  tab: AlbumTab,
  raw: string,
  entries: readonly [string, Id][],
  matched: ReadonlySet<Id>,
): string[] {
  const name = foldVariants(normalizeName(raw));
  const nameLen = [...name].length;
  if (nameLen < 2) return [];
  const knownFish = tab === 'fish' ? findFishCreatureId(name) : undefined;
  const options = new Map<Id, { label: string; rank: number }>();
  for (const [label, id] of entries) {
    if (matched.has(id)) continue;
    const candidate = foldVariants(normalizeName(label));
    const known = id === knownFish || candidate === name;
    if (!known && !isEditDistanceOne(name, candidate)) continue;
    // Prioritize known OCR variants, then a substitution over adding/removing a character.
    const rank = known ? 0 : [...candidate].length === nameLen ? 1 : 2;
    if (rank < (options.get(id)?.rank ?? Infinity)) options.set(id, { label, rank });
  }
  return [...options.values()].sort((a, b) => a.rank - b.rank).slice(0, 6).map(({ label }) => label);
}

/**
 * Looks names up in a catalog: as written, with character variants and known misreadings, and at last
 * a unique name one edit away, which is `guessed`.
 */
function nameLookup(tab: AlbumTab, entries: readonly [string, Id][]): (raw: string) => { id: Id; guessed: boolean } | null {
  const byNormalized = new Map<string, Id>();
  // A folded name shared by distinct IDs must not fall through to fuzzy matching.
  const byVariant = new Map<string, Id | null>();
  const normalizedEntries: [string, Id][] = [];
  for (const [label, id] of entries) {
    const norm = normalizeName(label);
    if (!norm) continue;
    byNormalized.set(norm, id);
    const folded = foldVariants(norm);
    const previous = byVariant.get(folded);
    byVariant.set(folded, previous === undefined || previous === id ? id : null);
    normalizedEntries.push([norm, id]);
  }
  return (raw) => {
    const clean = normalizeName(raw);
    if (!clean) return null;
    const folded = foldVariants(clean);
    const alias = OCR_ALIASES.get(clean) ?? OCR_ALIASES.get(folded);
    const known =
      byNormalized.get(clean) ??
      (alias ? (byNormalized.get(alias) ?? byVariant.get(foldVariants(alias))) : undefined) ??
      byVariant.get(folded);
    if (known !== undefined) return known === null ? null : { id: known, guessed: false };
    let matchedId: Id | null | undefined;
    // Fishing lookalikes (e.g. 赤紅 → 赤魟).
    if (tab === 'fish') matchedId = findFishCreatureId(clean);
    if (matchedId === undefined && [...clean].length >= 3) {
      // Allow short names only for one extra edge letter (z香鱼), not an interior edit.
      // Include longer competing names in the same uniqueness check before accepting it.
      const edge = /^(?:[a-zA-Z](\p{Script=Han}{2,})|(\p{Script=Han}{2,})[a-zA-Z])$/u.exec(folded);
      let fuzzyMatch = edge ? byVariant.get(edge[1] ?? edge[2]) : undefined;
      for (const [candidate, candidateId] of fuzzyMatch === null ? [] : normalizedEntries) {
        if ([...candidate].length < 3 || candidateId === fuzzyMatch) continue;
        if (!isEditDistanceOne(folded, foldVariants(candidate))) continue;
        if (fuzzyMatch !== undefined) {
          fuzzyMatch = null;
          break;
        }
        fuzzyMatch = candidateId;
      }
      matchedId = fuzzyMatch;
    }
    return matchedId == null ? null : { id: matchedId, guessed: true };
  };
}

interface ResolvedTab {
  ids: Id[];
  /** 每个名字都认准了（不是猜的），件数也和标题一样：没读到的就是没收集 */
  whole: boolean;
  total: number;
  summary: AlbumTabSummary;
}

function resolveTab(
  tab: AlbumTab,
  results: AlbumResults,
  entries: readonly [string, Id][],
): ResolvedTab | null {
  if (!Object.prototype.hasOwnProperty.call(results, tab) || results[tab] === undefined) {
    return null;
  }
  const result = results[tab];
  if (!result || typeof result !== 'object') {
    throw new Error(i18n.t('album.invalid'));
  }
  const { names, count } = result;
  if (!Array.isArray(names) || names.some((name) => typeof name !== 'string')) {
    throw new Error(i18n.t('album.invalid'));
  }
  if (!Number.isSafeInteger(count) || count < 0) {
    throw new Error(i18n.t('album.invalid'));
  }

  const lookup = nameLookup(tab, entries);
  const ids = new Set<Id>();
  const unmatched: string[] = [];
  const missing: number[] = [];
  let blankCount = 0;
  let guessed = false;
  for (const [index, raw] of names.entries()) {
    if (!normalizeName(raw)) {
      blankCount++;
      continue;
    }
    const match = lookup(raw);
    if (match) {
      ids.add(match.id);
      guessed ||= match.guessed;
    } else {
      unmatched.push(raw.trim());
      missing.push(index);
    }
  }

  return {
    ids: [...ids],
    whole: !result.picked && !guessed && ids.size === count && names.length === count,
    total: Number.isSafeInteger(result.total) ? result.total! : 0,
    summary: {
      tab,
      matched: ids.size,
      expected: count,
      unmatched,
      suggestions: missing.flatMap((index) => {
        const raw = names[index];
        const candidates = suggestNames(tab, raw, entries, ids);
        return candidates.length ? [{ tab, index, raw, candidates }] : [];
      }),
      blankCount,
    },
  };
}

export const progressKeyOf = (group: AlbumGroup) => `arrowpetit-${group}-owned-v1`;

const KNOWN_CREATURE_IDS = new Set(creatures.map((c) => c.id));

export function readCreatureCounts() {
  const owned = readKnownProgress('arrowpetit-creature-owned-v1', KNOWN_CREATURE_IDS);
  const counts = {} as Record<CreatureTab, { owned: number; total: number }>;
  for (const tab of CREATURE_TABS) {
    const items = creatures.filter((c) => c.kind === CREATURE_KINDS[tab]);
    counts[tab] = { owned: items.filter((c) => owned.has(c.id)).length, total: items.length };
  }
  return counts;
}

const KNOWN_CROP_IDS = new Set<Id>(CROP_CATALOG.flatMap((c) => c.fruits.map((f) => f.id)));
const KNOWN_FLOWER_IDS = new Set<Id>(
  Array.from(flowerTargets.values(), ({ family, color }) => flowerKey(family, color)),
);
const KNOWN_CUISINE_IDS = new Set<Id>(CUISINE_RECIPES.map((r) => r.id));

function knownIdsOf(group: AlbumGroup): ReadonlySet<Id> {
  switch (group) {
    case 'creature': return KNOWN_CREATURE_IDS;
    case 'crop': return KNOWN_CROP_IDS;
    case 'flower': return KNOWN_FLOWER_IDS;
    case 'cuisine': return KNOWN_CUISINE_IDS;
    default: return livingCatalogs.get(group)?.ids ?? new Set();
  }
}

function defaultOwnedIds(
  group: AlbumGroup,
  knownIds: ReadonlySet<Id>,
): Set<Id> {
  if (group === 'flower') {
    // Match FlowerWorkbenchModal.loadOwnedSet(), which defaults unset/corrupt storage to base flowers.
    return new Set<Id>(getAllBaseFlowerKeys().filter((id) => knownIds.has(id)));
  }
  return new Set<Id>();
}

/** Read and normalize existing workbench progress, matching legacy ID migration and corrupt-JSON tolerance. */
function readStoredOwnedIds(
  group: AlbumGroup,
  raw: string | null,
): { ids: Set<Id>; validStorage: boolean } {
  const knownIds = knownIdsOf(group);
  if (raw === null) return { ids: defaultOwnedIds(group, knownIds), validStorage: true };
  let parsed: unknown;
  try {
    parsed = JSON.parse(raw);
  } catch {
    return { ids: defaultOwnedIds(group, knownIds), validStorage: false };
  }
  if (!Array.isArray(parsed)) {
    return { ids: defaultOwnedIds(group, knownIds), validStorage: false };
  }

  const normalized = new Set<Id>();
  for (const item of parsed) {
    if (group === 'crop') {
      if (typeof item === 'number' && Number.isSafeInteger(item) && knownIds.has(item)) {
        normalized.add(item);
      }
      continue;
    }
    if (typeof item !== 'string') continue;
    let id = item;
    if (group === 'flower' && id === 'daisy:champagne') {
      id = 'daisy:pastel_pink';
    } else if (group === 'cuisine') {
      id = LEGACY_RECIPE_ID_MAP[id] ?? id;
    }
    if (knownIds.has(id)) {
      normalized.add(id);
    }
  }
  return { ids: normalized, validStorage: true };
}

/**
 * 一组里原来有哪些（`old`），补上 `add` 以后有哪些（`next`，不用改时为 null），都从存着的 `raw` 算起。
 * 没标过的花默认算有基础花色，那不是玩家标的：这一类整个读全了（`settled`）就以读到的为准
 */
function withAdded(
  group: AlbumGroup,
  raw: string | null,
  add: Iterable<Id>,
  settled: boolean,
): { old: ReadonlySet<Id>; next: Id[] | null } {
  const stored = readStoredOwnedIds(group, raw);
  const onlyAssumed = settled && (raw === null || !stored.validStorage) && stored.ids.size > 0;
  const old = onlyAssumed ? new Set<Id>() : stored.ids;
  const next = new Set([...old, ...add]);
  return { old, next: next.size > old.size || !stored.validStorage || onlyAssumed ? [...next] : null };
}

/** 存着的 JSON 里玩家标了哪些。没存过、存坏了的花会当作有基础花色，那不是玩家标的 */
export function markedIds(group: AlbumGroup, raw: string | null): Set<Id> {
  const { ids, validStorage } = readStoredOwnedIds(group, raw);
  return raw !== null && validStorage ? ids : new Set();
}

function catalogEntriesForTab(tab: AlbumTab): [string, Id][] {
  const living = livingSectionOf(tab);
  if (living) {
    // 游戏的页签和图鉴的分类不是一一对应，而每边的名字都不重复，所以在整份图鉴里找
    const catalog = livingCatalogs.get(living);
    if (!catalog) throw new Error(`the ${living} catalog is not loaded`);
    return catalog.items.map((item) => [item.name, String(item.id)]);
  }
  if (tab === 'fish' || tab === 'land' || tab === 'star') {
    const kind = CREATURE_KINDS[tab];
    return creatures.filter((c) => c.kind === kind).map((c) => [c.names['zh-CN'], c.id]);
  }
  if (tab === 'crop') {
    return CROP_CATALOG.flatMap((c) => c.fruits.map((f) => [f.name, f.id] as [string, number]));
  }
  if (tab === 'flower') {
    return Array.from(flowerTargets.values()).flatMap(({ family, color }) => {
      const iconName = getFlowerIconName(family, color);
      const id = flowerKey(family, color);
      const pairs: [string, string][] = [[iconName, id]];
      if (family === 'portulaca') {
        pairs.push([iconName.replace('大花马齿苋', '马齿苋'), id]);
      }
      return pairs;
    });
  }
  return CUISINE_RECIPES.map((r) => [r.name, r.id]);
}

/** 图鉴里应该在这几页上的物品。肤色没有页签，游戏里看不到收没收集 */
function itemsOnTabs(tabs: readonly AlbumTab[]): Id[] {
  const clothes = livingSectionOf(tabs[0]) === 'clothing' ? livingCatalogs.get('clothing') : undefined;
  if (clothes) return clothes.items.filter(({ kind }) => kind !== 'skin-tone').map(({ id }) => String(id));
  return [...new Set(catalogEntriesForTab(tabs[0]).map(([, id]) => id))];
}

/** 物品在客户端语言里的名字 */
function itemName(group: AlbumGroup, id: Id): string {
  const language = uiLanguage();
  if (group === 'creature') return handbookName(creatureById.get(String(id))!.names, language);
  if (group === 'crop') {
    const fruit = CROP_CATALOG.flatMap(({ fruits }) => fruits).find((item) => item.id === id)!;
    return localizedItemName(fruit.name, undefined, language);
  }
  if (group === 'flower') {
    const { family, color } = [...flowerTargets.values()].find((item) => flowerKey(item.family, item.color) === id)!;
    return getFlowerDisplayName(family, color);
  }
  if (group === 'cuisine') return getRecipeName(CUISINE_RECIPES.find((recipe) => recipe.id === id)!);
  return livingItemName!(livingCatalogs.get(group)!.byId.get(String(id))!, language);
}

/** 把扫描读到的物品名换成家具图鉴或服饰图鉴里的 id，和同步万象收藏用同一套规则；找不到时为 null。先调用 `loadLivingCatalogs` */
export function livingIdResolver(section: LivingCatalogId): (name: string) => string | null {
  const tab = section === 'furniture' ? FURNITURE_TABS[0] : CLOTHING_TABS[0];
  const resolve = nameLookup(tab, catalogEntriesForTab(tab));
  return (name) => {
    const match = resolve(name);
    return match && String(match.id);
  };
}

/** Material categories that 万象收藏 covers; forage and basic materials are not in it. */
export type CollectedCategory = 'aquatic' | 'coastal' | 'crop' | 'flower';

/**
 * Cooking ingredients the handbook marks as collected, as material ids.
 * `categories` lists only the groups that have saved progress, so a group the user never
 * synced or ticked reads as "unknown" rather than "nothing collected".
 */
export function collectedIngredients(): { items: string[]; categories: CollectedCategory[] } {
  const names = new Set<string>();
  const categories: CollectedCategory[] = [];
  const stored = (group: 'creature' | 'crop' | 'flower') => {
    const raw = localStorage.getItem(`arrowpetit-${group}-owned-v1`);
    if (raw === null) return null;
    const { ids, validStorage } = readStoredOwnedIds(group, raw);
    return validStorage ? ids : null;
  };
  const creatureIds = localStorage.getItem(CREATURES_FROM_BAG_KEY) === null ? stored('creature') : null;
  if (creatureIds) {
    categories.push('aquatic', 'coastal');
    for (const creature of creatures) {
      if (creature.kind !== CREATURE_KINDS.land && creatureIds.has(creature.id)) names.add(creature.names['zh-CN']);
    }
  }
  const cropIds = stored('crop');
  if (cropIds) {
    categories.push('crop');
    for (const crop of CROP_CATALOG) for (const fruit of crop.fruits) if (cropIds.has(fruit.id)) names.add(fruit.name);
  }
  const flowerIds = stored('flower');
  if (flowerIds) {
    categories.push('flower');
    for (const { family, color } of flowerTargets.values()) {
      if (flowerIds.has(flowerKey(family, color))) names.add(getFlowerIconName(family, color));
    }
  }
  const covered = new Set<string>(categories);
  const items = new Set<string>();
  for (const name of names) {
    const material = getMaterialByName(name);
    if (material && covered.has(material.category)) items.add(String(material.id));
  }
  return { items: [...items].sort(), categories };
}

/** Resolve a catalog label (or variant alias) on a tab to its canonical item ID. */
export function resolveAlbumItemId(tab: AlbumTab, label: string): Id | null {
  const clean = normalizeName(label);
  if (!clean) return null;
  const folded = foldVariants(clean);
  const alias = OCR_ALIASES.get(clean) ?? OCR_ALIASES.get(folded);
  const aliasFolded = alias ? foldVariants(alias) : null;
  for (const [entryLabel, id] of catalogEntriesForTab(tab)) {
    const norm = normalizeName(entryLabel);
    if (norm === clean || (alias && norm === alias)) return id;
    const entryFolded = foldVariants(norm);
    if (entryFolded === folded || (aliasFolded && entryFolded === aliasFolded)) return id;
  }
  return null;
}

/**
 * Compute an album sync plan without mutating `localStorage` or the cooking record. Call
 * `loadLivingNames(results)` first.
 *
 * What was read is added even when other names fail OCR; those are in `summaries`. A tab of which every
 * name was told without a guess, as many as its title says, settles what is not collected as well: `marks`
 * beyond that are `stale`, unless the title counts fewer things than the handbook has for the tab. Then some
 * have no place there, and nothing says which. The tabs of furniture and clothing do not correspond to the
 * handbook's own kinds, so there it takes all of them.
 */
export function planAlbumSync(results: AlbumResults, marks: AlbumMarks = new Map()): AlbumSyncPlan {
  const completedTabs = ALBUM_TABS.filter((tab) => results[tab] !== undefined);
  if (!completedTabs.length) throw new Error(i18n.t('album.empty'));

  const resolved: Partial<Record<AlbumTab, ResolvedTab>> = {};
  for (const tab of completedTabs) {
    const item = resolveTab(tab, results, catalogEntriesForTab(tab));
    if (item) resolved[tab] = item;
  }
  const summaries = completedTabs.flatMap((tab) => (resolved[tab] ? [resolved[tab].summary] : []));

  /** 每组有哪些页签；放在一起的要都读全了，才知道哪些没收集 */
  const groups: { group: AlbumGroup; scopes: readonly (readonly AlbumTab[])[] }[] = [
    { group: 'creature', scopes: CREATURE_TABS.map((tab) => [tab]) },
    { group: 'crop', scopes: [['crop']] },
    { group: 'flower', scopes: [['flower']] },
    { group: 'cuisine', scopes: [['dishes']] },
    { group: 'furniture', scopes: [FURNITURE_TABS] },
    { group: 'clothing', scopes: [CLOTHING_TABS] },
  ];

  const changes: AlbumStorageChange[] = [];
  const stale: AlbumStale[] = [];
  const uncovered: AlbumUncovered[] = [];
  for (const { group, scopes } of groups) {
    const present = scopes.flat().filter((tab) => resolved[tab] !== undefined);
    if (!present.length) continue;
    const read = new Set(present.flatMap((tab) => resolved[tab]!.ids));
    const whole = scopes.filter((tabs) => tabs.every((tab) => resolved[tab]?.whole)).map((tabs) => {
      const ids = itemsOnTabs(tabs);
      const total = tabs.reduce((sum, tab) => sum + resolved[tab]!.total, 0);
      return { tabs, ids, total, covered: total >= ids.length };
    });
    const settled = whole.length === scopes.length && whole.every(({ covered }) => covered);
    const { old, next } = withAdded(group, readAlbumProgress(progressKeyOf(group)), read, settled);
    if (next) changes.push({ group, add: [...read].filter((id) => !old.has(id)), settled });
    const gone: Id[] = [];
    for (const { tabs, ids, total, covered } of whole) {
      const absent = ids.filter((id) => old.has(id) && marks.get(group)?.has(id) && !read.has(id));
      if (covered) gone.push(...absent);
      else if (absent.length) uncovered.push({ group, tabs, total, known: ids.length });
    }
    if (gone.length) stale.push({ group, ids: gone, names: gone.map((id) => itemName(group, id)) });
  }

  return withTotals({ changes, stale, uncovered, summaries, wholeTabs: completedTabs.filter((tab) => resolved[tab]?.whole) });
}

/** 算上几页合起来的数 */
function withTotals(plan: Pick<AlbumSyncPlan, 'changes' | 'stale' | 'uncovered' | 'summaries' | 'wholeTabs'>): AlbumSyncPlan {
  const { changes, summaries } = plan;
  const completedTabs = summaries.map(({ tab }) => tab);
  const totalUnmatched = summaries.reduce((sum, s) => sum + s.unmatched.length, 0);
  const totalShortfall = summaries.reduce((sum, s) => sum + Math.max(0, s.expected - s.matched), 0);
  const totalMissing = summaries.reduce(
    (sum, s) => sum + Math.max(s.unmatched.length, Math.max(0, s.expected - s.matched)),
    0,
  );

  return {
    ...plan,
    completedTabs,
    totalMatched: summaries.reduce((sum, s) => sum + s.matched, 0),
    totalAdded: changes.reduce((sum, { add }) => sum + add.length, 0),
    totalUnmatched,
    totalShortfall,
    totalMissing,
    partial: completedTabs.length !== DEFAULT_TABS.length || completedTabs.some((tab) => !DEFAULT_TABS.includes(tab)),
  };
}

/** 计划里菜品的那部分，或者菜品以外的：菜品按账号存，别的几个账号共用。没有这样的页时为 null */
export function partOfPlan(plan: AlbumSyncPlan, part: 'dishes' | 'shared'): AlbumSyncPlan | null {
  const inPart = <T extends { group: AlbumGroup }>(entries: readonly T[]) =>
    entries.filter(({ group }) => (group === 'cuisine') === (part === 'dishes'));
  const summaries = plan.summaries.filter(({ tab }) => (tab === 'dishes') === (part === 'dishes'));
  return summaries.length ? withTotals({
    changes: inPart(plan.changes), stale: inPart(plan.stale), uncovered: inPart(plan.uncovered), summaries,
    wholeTabs: plan.wholeTabs.filter((tab) => summaries.some((summary) => summary.tab === tab)),
  }) : null;
}

/** 一组标记怎么改：从存着的 `raw` 算出改好以后有哪些，不用改时为 null */
interface AlbumEdit {
  group: AlbumGroup;
  edit: (raw: string | null) => Id[] | null;
}

/**
 * 写下这些改动，再通知各工作台。菜品由主机端写盘，先等它：它没存下，本机的几组一样也不动。本机的几组接着在同一刻里写完，
 * 从那一刻存着的改起，等待期间别的页面改的都还在；有一组存不下，已经写的就放回去，菜品已经存好时在错误里说明
 */
async function commitChanges(edits: readonly AlbumEdit[]): Promise<void> {
  const dishes = edits.find(({ group }) => group === 'cuisine')?.edit(readAlbumProgress(DISH_PROGRESS_KEY));
  if (dishes) {
    if (!dishStorage) throw new Error(i18n.t('album.dishRecordUnavailable'));
    await dishStorage.setItem(DISH_PROGRESS_KEY, JSON.stringify(dishes));
    dispatchWorkbenchProgressReload(DISH_PROGRESS_KEY);
  }

  const written: { key: string; before: string | null }[] = [];
  try {
    for (const { group, edit } of edits) {
      if (group === 'cuisine') continue;
      const key = progressKeyOf(group);
      const before = localStorage.getItem(key);
      const next = edit(before);
      if (!next) continue;
      localStorage.setItem(key, JSON.stringify(next));
      written.push({ key, before });
    }
  } catch (error) {
    for (const { key, before } of written) {
      if (before === null) localStorage.removeItem(key);
      else localStorage.setItem(key, before);
    }
    if (!dishes) throw error;
    throw new Error(i18n.t('album.onlyDishesSaved', { error: error instanceof Error ? error.message : String(error) }));
  }
  for (const { key } of written) dispatchWorkbenchProgressReload(key);
}

/** Save what the plan adds. */
export async function commitAlbumSync(plan: AlbumSyncPlan): Promise<string> {
  await commitChanges(plan.changes.map(({ group, add, settled }) => ({
    group, edit: (raw) => withAdded(group, raw, add, settled).next,
  })));
  if (plan.wholeTabs.includes('fish') && plan.wholeTabs.includes('star')) localStorage.removeItem(CREATURES_FROM_BAG_KEY);
  return formatAlbumSyncMessage(plan);
}

/** 取消这些标记，确认之前手动改过的其他标记不受影响 */
export async function unmarkStale(stale: readonly AlbumStale[]): Promise<void> {
  await commitChanges(stale.map(({ group, ids }) => ({
    group,
    edit: (raw) => {
      if (group === 'cuisine' && raw === null) throw new Error(i18n.t('album.dishRecordUnavailable'));
      const owned = readStoredOwnedIds(group, raw).ids;
      const kept = [...owned].filter((id) => !ids.includes(id));
      return kept.length < owned.size ? kept : null;
    },
  })));
}

/** 扫描背包能认出来、图鉴里又记收集的几类 */
export type BagCollection = 'creature' | LivingCatalogId;

/**
 * 把背包里有的物品标成已收集，只加不减；图鉴里没有的 id 不管。返回新标的种数。
 * 家具和服饰先调用 `loadLivingCatalogs`
 */
export function markCollected(group: BagCollection, ids: Iterable<string>): number {
  const known = knownIdsOf(group);
  if (!known.size) throw new Error(`the ${group} catalog is not loaded`);
  const key = progressKeyOf(group);
  const before = readAlbumProgress(key);
  const { ids: owned, validStorage } = readStoredOwnedIds(group, before);
  const added = new Set([...ids].filter((id) => known.has(id) && !owned.has(id)));
  if (!added.size) return 0;
  if (group === 'creature' && (before === null || !validStorage)) localStorage.setItem(CREATURES_FROM_BAG_KEY, '1');
  localStorage.setItem(key, JSON.stringify([...owned, ...added]));
  dispatchWorkbenchProgressReload(key);
  return added.size;
}

export function formatAlbumSyncMessage(plan: AlbumSyncPlan): string {
  const summaryMap = new Map(plan.summaries.map((s) => [s.tab, s.matched]));
  const missing = plan.totalMissing;
  if (missing > 0) {
    return i18n.t('album.savedWithUnmatched', {
      matched: plan.totalMatched,
      added: plan.totalAdded,
      unmatched: missing,
    });
  }
  if (plan.partial) {
    return i18n.t('album.partialSaved', {
      size: plan.completedTabs.length,
      matched: plan.totalMatched,
      added: plan.totalAdded,
    });
  }
  return i18n.t('album.saved', {
    creatures:
      (summaryMap.get('fish') ?? 0) +
      (summaryMap.get('land') ?? 0) +
      (summaryMap.get('star') ?? 0),
    crops: summaryMap.get('crop') ?? 0,
    flowers: summaryMap.get('flower') ?? 0,
    dishes: summaryMap.get('dishes') ?? 0,
  });
}
