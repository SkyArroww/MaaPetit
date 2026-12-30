/**
 * 「同步万象收藏」能问要不要取消的标记：开始扫描时就标着的，去掉玩家选过「保留」的。
 * 之后才标的，游戏里那一页可能已经读过了，没有也不说明什么。
 */
import {
  markedIds, progressKeyOf, readDishMarks, type AlbumGroup, type AlbumMarks, type AlbumStale,
} from './albumProgress';

/** 存在这台设备上、几个账号共用的几组 */
const SHARED_GROUPS = ['creature', 'crop', 'flower', 'furniture', 'clothing'] as const;
const KEPT_KEY = 'arrowpetit-album-kept-v1';

/** 开始扫描时存着的，都是 JSON：物品表要到读完才加载，那时再解析 */
export interface MarksAtStart {
  shared: ReadonlyMap<AlbumGroup, string | null>;
  /** 菜品，按账号 */
  dishes: ReadonlyMap<string, string | null>;
}

export async function takeMarks(): Promise<MarksAtStart> {
  const shared = new Map(SHARED_GROUPS.map((group) => [group, localStorage.getItem(progressKeyOf(group))] as const));
  return { shared, dishes: await readDishMarks().catch(() => new Map()) };
}

/** 保留了哪些菜按账号分开记 */
const keptUnder = (group: AlbumGroup, account: string | null) => (group === 'cuisine' ? `${group} ${account}` : group);

function readKept(): Record<string, AlbumStale['ids']> {
  try {
    const kept: unknown = JSON.parse(localStorage.getItem(KEPT_KEY) ?? '{}');
    if (typeof kept !== 'object' || kept === null) return {};
    return Object.fromEntries(Object.entries(kept).filter(([, ids]) => Array.isArray(ids)));
  } catch {
    return {};
  }
}

/** 记下玩家选了保留的，以后不再问 */
export function keepMarks(stale: readonly AlbumStale[], account: string | null): void {
  const kept = readKept();
  for (const { group, ids } of stale) {
    const key = keptUnder(group, account);
    kept[key] = [...new Set([...(kept[key] ?? []), ...ids])];
  }
  localStorage.setItem(KEPT_KEY, JSON.stringify(kept));
}

/** 读的是 `account` 的图鉴时能问的。先加载物品表（`loadLivingNames`） */
export function askableMarks({ shared, dishes }: MarksAtStart, account: string | null): AlbumMarks {
  const kept = readKept();
  const stored: [AlbumGroup, string | null][] = [...shared];
  if (account !== null) stored.push(['cuisine', dishes.get(account) ?? null]);
  return new Map(stored.map(([group, raw]) => {
    const ids = markedIds(group, raw);
    for (const id of kept[keptUnder(group, account)] ?? []) ids.delete(id);
    return [group, ids];
  }));
}
