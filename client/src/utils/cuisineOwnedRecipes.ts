/**
 * 图鉴收集（已收集到图鉴的菜）。按账号存在料理记录的 `collected_recipes` 里，
 * 料理食谱工作台的勾选和「同步万象收藏」都读写这一份。
 *
 * 旧版本存在本机 localStorage 的 `arrowpetit-cuisine-owned-v1`（不分账号）。第一次打开时，
 * 如果当前账号的记录里还没有这个字段，就把本机的旧勾选迁移进去一次。
 */
import type { CuisineRecord } from '@/services/cuisineRecordService';
import { CUISINE_RECIPES, LEGACY_RECIPE_ID_MAP } from './cuisineRecipes';

export const LEGACY_OWNED_STORAGE_KEY = 'arrowpetit-cuisine-owned-v1';
/** 本机旧勾选迁移进了哪个账号；迁移进 default 的，识别到游戏账号后再迁移一次 */
export const OWNED_MIGRATED_STORAGE_KEY = 'arrowpetit-cuisine-owned-migrated-v1';

const VALID_RECIPE_IDS: ReadonlySet<string> = new Set(CUISINE_RECIPES.map((recipe) => recipe.id));

/** 换成现在的菜谱 id，去掉认不出的 */
function knownRecipeIds(values: Iterable<unknown>): Set<string> {
  const ids = new Set<string>();
  for (const value of values) {
    if (typeof value !== 'string') continue;
    const id = LEGACY_RECIPE_ID_MAP[value] ?? value;
    if (VALID_RECIPE_IDS.has(id)) ids.add(id);
  }
  return ids;
}

/** 账号记录里已收集的菜；没有记录时为空 */
export function ownedRecipeIds(record: CuisineRecord | null | undefined): Set<string> {
  return knownRecipeIds(record?.collected_recipes?.items ?? []);
}

/**
 * 当前账号有没有图鉴数据（同步过万象收藏或勾选过）。没有时「未烹饪」只按待掌握判断，
 * 自由烹饪专属菜也不知道收没收集。记录里有 collected_recipes 字段（哪怕是空的）就算有。
 */
export function hasCuisineAlbumData(record: CuisineRecord | null | undefined, owned: ReadonlySet<string>): boolean {
  return owned.size > 0 || record?.collected_recipes != null;
}

/** 本机旧版本的勾选；没有或读不出时为空 */
export function readLegacyOwnedRecipes(): string[] {
  try {
    const raw = localStorage.getItem(LEGACY_OWNED_STORAGE_KEY);
    if (!raw) return [];
    const parsed: unknown = JSON.parse(raw);
    return Array.isArray(parsed) ? [...knownRecipeIds(parsed)] : [];
  } catch {
    return [];
  }
}

/**
 * 把记录里的名单改成 next 要发的增量修改。只取消认得出的菜：记录里认不出的 id
 * （比如以后版本的新菜）原样保留。
 */
export function collectedRecipeChanges(
  current: readonly string[],
  next: Iterable<string>,
): Record<string, boolean> {
  const wanted = knownRecipeIds(next);
  const have = new Set(current);
  const changes: Record<string, boolean> = {};
  for (const id of wanted) if (!have.has(id)) changes[id] = true;
  for (const id of have) if (VALID_RECIPE_IDS.has(id) && !wanted.has(id)) changes[id] = false;
  return changes;
}
