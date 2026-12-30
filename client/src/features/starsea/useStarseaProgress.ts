import { useTranslation } from 'react-i18next';
import type { ChestMark } from '@/components/handbook/IsletChest';
import { useHandbookProgress } from '@/hooks/useHandbookProgress';
import { handbookName } from '@/utils/handbook';
import { creatures } from '@/utils/handbookCreatures';
import { useHandbookRecord } from '@/hooks/useHandbookRecord';
import { chestIsletIds, getIsletChestCard, getIsletCreatureIds, isletById, type Islet } from '@/utils/handbookStarsea';

const IDS = new Set(isletById.keys());
/** 生物图鉴的收集记录：星海页只读它（万象收藏同步也写这一份），标星屿去过不会改它 */
const CREATURE_RECORD_KEY = 'arrowpetit-creature-owned-v1';
const CREATURE_IDS: ReadonlySet<string> = new Set(creatures.map((creature) => creature.id));

/**
 * 岛上的生物收集了几种：只算生物图鉴里有的（同一种只算一次）。星海表里还有图鉴登记不了的条目
 * （如蓝洞屿、邂逅·黄昏海滨之屿的贝壳 42016、42015），算进去就永远收不全。
 */
export function caughtProgress(ids: readonly string[], caught: ReadonlySet<string>): { caught: number; count: number } {
  const known = [...new Set(ids)].filter((id) => CREATURE_IDS.has(id));
  return { caught: known.filter((id) => caught.has(id)).length, count: known.length };
}

export function useStarseaProgress(open: boolean, locale: string) {
  const { t } = useTranslation();
  // 只记星屿去没去过；批量标记也只改这一份，不会把岛上的生物记成已收集
  const { owned, saveFailed, toggle, mark } = useHandbookProgress(
    'arrowpetit-starsea-visited-v1',
    IDS,
    open,
    (isletId) => {
      const islet = isletById.get(isletId);
      return islet ? handbookName(islet.names, locale) : undefined;
    },
  );
  const caught = useHandbookRecord(CREATURE_RECORD_KEY, CREATURE_IDS, open);
  const chests = useHandbookProgress('arrowpetit-starsea-chest-v1', chestIsletIds, open);
  const chestOf = (id: string): ChestMark | undefined =>
    chestIsletIds.has(id)
      ? { opened: chests.owned.has(id), onToggle: () => chests.toggle(id), card: getIsletChestCard(id) }
      : undefined;
  /** 卡片上岛上生物收集了几种（按生物图鉴的记录，同一种只算一次） */
  const caughtLabel = (item: Islet) => {
    const progress = caughtProgress(getIsletCreatureIds(item), caught);
    return progress.count > 0 ? t('handbook.isletCaught', progress) : t('handbook.isletCaughtNone');
  };
  /** 列表「生物」一栏窄，只写「已收集 / 总数」，没有图鉴条目写「—」；完整说明放在悬停提示里 */
  const caughtShort = (item: Islet) => {
    const progress = caughtProgress(getIsletCreatureIds(item), caught);
    return progress.count > 0 ? `${progress.caught} / ${progress.count}` : '—';
  };

  return {
    owned, saveFailed, toggle, mark, caught, chests, chestOf, caughtLabel, caughtShort, total: IDS.size,
  };
}
