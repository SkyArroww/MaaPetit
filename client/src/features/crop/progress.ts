import { readKnownProgress } from '@/utils/handbook';
import { CROP_CATALOG } from '@/utils/cropPlantingData';

export const CROP_OWNED_KEY = 'arrowpetit-crop-owned-v1';
export const CROP_META_KEY = 'arrowpetit-crop-meta-v1';

interface StoredCropMeta {
  plantingLevel: number;
  pityCount: number;
}

export const KNOWN_FRUIT_IDS = new Set(CROP_CATALOG.flatMap((crop) => crop.fruits.map((fruit) => fruit.id)));

export function loadOwnedFruits(): Set<number> {
  return readKnownProgress(CROP_OWNED_KEY, KNOWN_FRUIT_IDS);
}

export function loadCropMeta(): StoredCropMeta {
  try {
    const raw = localStorage.getItem(CROP_META_KEY);
    if (raw) {
      const parsed = JSON.parse(raw) as Partial<StoredCropMeta>;
      return {
        plantingLevel: Math.max(1, Math.min(12, typeof parsed?.plantingLevel === 'number' ? Math.trunc(parsed.plantingLevel) : 6)),
        pityCount: Math.max(0, Math.min(4, typeof parsed?.pityCount === 'number' ? Math.trunc(parsed.pityCount) : 0)),
      };
    }
  } catch {
    // 忽略损坏缓存
  }
  return { plantingLevel: 6, pityCount: 0 };
}
