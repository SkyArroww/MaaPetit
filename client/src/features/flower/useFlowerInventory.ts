import { useCallback, useMemo, useState } from 'react';
import { useSaveWorkbenchProgress } from '@/hooks/useSaveWorkbenchProgress';
import {
  FLOWER_INVENTORY_KEY, KNOWN_FLOWER_KEYS, collectFlowers, getParentStockUpdate, readInventory, updateFlowerStock,
  type FlowerInventory,
} from '@/utils/flowerBoard';
import {
  flowerKey, getAllBaseFlowerKeys, getFamilyColorTiers, type FlowerColorId, type FlowerFamilyId,
} from '@/utils/flowerHybrid';
import { availableStock, LEDGER_KEY, loadLedger, reconcileStockNotes, type Ledger } from '@/utils/flowerJournal';
import { isShopFlower, withShopFlowers } from '@/utils/handbookFlowers';

const OWNED_STORAGE_KEY = 'arrowpetit-flower-owned-v1';

function loadOwnedSet(): Set<string> {
  try {
    const raw = localStorage.getItem(OWNED_STORAGE_KEY);
    if (raw) {
      const parsed = JSON.parse(raw);
      if (Array.isArray(parsed)) {
        return new Set(
          parsed
            .filter((item): item is string => typeof item === 'string')
            .map((item) => (item === 'daisy:champagne' ? 'daisy:pastel_pink' : item))
            .filter((item) => KNOWN_FLOWER_KEYS.has(item)),
        );
      }
    }
  } catch {
    // 忽略损坏的本地存储
  }
  return new Set(getAllBaseFlowerKeys());
}

// 扫描与试算统一按商店花无限计算，扫描数量变化不会冲掉手填的试算值。
function availableForLayout(inventory: FlowerInventory, ledger: Ledger) {
  return withShopFlowers(availableStock(inventory, ledger));
}

export function previewParentCounts(
  inventory: FlowerInventory, ledger: Ledger, family: FlowerFamilyId, counts: Partial<Record<FlowerColorId, number>>,
) {
  const edited = { ...counts };
  for (const color of Object.keys(edited) as FlowerColorId[]) {
    // 商店花的试算数量不写回，其他花需加回已预留的数量。
    if (isShopFlower(family, color)) delete edited[color];
    else edited[color] = edited[color]! + (ledger[flowerKey(family, color)]?.reserve ?? 0);
  }
  return getParentStockUpdate(inventory, family, edited);
}

export function useFlowerInventory(open: boolean) {
  // 收集进度（本地持久化）
  const [owned, setOwned] = useState<Set<string>>(() => loadOwnedSet());

  const [inventory, setInventory] = useState(readInventory);
  const [ledger, setLedger] = useState(loadLedger);
  const ledgerFailed = useSaveWorkbenchProgress(LEDGER_KEY, ledger, open, undefined, { load: loadLedger, apply: setLedger });
  const available = useMemo(() => availableForLayout(inventory, ledger), [inventory, ledger]);
  const saveFailed = useSaveWorkbenchProgress(OWNED_STORAGE_KEY, owned, open, undefined, {
    load: loadOwnedSet,
    apply: setOwned,
  });
  const inventorySaveFailed = useSaveWorkbenchProgress(FLOWER_INVENTORY_KEY, inventory, open, undefined, {
    load: readInventory,
    apply: setInventory,
  });

  const toggleOwned = (family: FlowerFamilyId, color: FlowerColorId) => {
    const key = flowerKey(family, color);
    setOwned((prev) => {
      const next = new Set(prev);
      if (next.has(key)) next.delete(key);
      else next.add(key);
      return next;
    });
  };

  const markOwned = (keys: readonly string[], checked: boolean) => {
    setOwned(prev => {
      const next = new Set(prev);
      for (const key of keys) {
        if (checked) next.add(key);
        else next.delete(key);
      }
      return next;
    });
  };
  const collectOwned = useCallback((keys: readonly string[]) => {
    setOwned((prev) => collectFlowers(prev, keys));
  }, []);
  const resetOwned = () => setOwned(new Set(getAllBaseFlowerKeys()));

  const setFamilyOwnedAll = (family: FlowerFamilyId, selectAll: boolean) => {
    const tiers = getFamilyColorTiers(family);
    setOwned((prev) => {
      const next = new Set(prev);
      for (const tier of tiers) {
        const key = flowerKey(family, tier.color);
        if (selectAll || tier.generation === 0) next.add(key);
        else next.delete(key);
      }
      return next;
    });
  };

  // 同一操作内把新可用量交给排阵，避免等库存生效后再同步试算草稿。
  const commitInventory = useCallback((
    next: FlowerInventory, nextLedger = reconcileStockNotes(ledger, inventory, next, false),
  ) => {
    if (nextLedger !== ledger) setLedger(nextLedger);
    setInventory(next);
    return availableForLayout(next, nextLedger);
  }, [inventory, ledger]);
  const clearInventory = () => commitInventory({}, reconcileStockNotes(ledger, inventory, {}, true));
  const setStock = (family: FlowerFamilyId, color: FlowerColorId, count: number) => {
    const next = updateFlowerStock(inventory, family, color, count);
    // 仅在图鉴卡片上填入正数时自动标记收集，即使手头数量未变。
    if (count > 0) setOwned((prev) => collectFlowers(prev, [flowerKey(family, color)]));
    return next === inventory ? available : commitInventory(next);
  };

  return {
    owned, toggleOwned, markOwned, collectOwned, resetOwned, setFamilyOwnedAll,
    inventory, ledger, available, commitInventory, clearInventory, setStock,
    saveFailed, inventorySaveFailed, ledgerFailed,
  };
}
