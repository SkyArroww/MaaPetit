import type { FlowerMinimums } from './flowerCandidates';
import type { SolveMultiRecipeParams } from './flowerHybrid';

export const FLOWER_SECONDS_KEY = 'arrowpetit-flower-solver-seconds-v1';
export const DEFAULT_FLOWER_SECONDS = 5;
export const MIN_FLOWER_SECONDS = 1;
export const MAX_FLOWER_SECONDS = 30;

// 只缓存当前工作台上次搜索。版本、排阵输入和逐色下限共同标识问题，时间仅影响本次执行。
export function flowerInputKey(params: SolveMultiRecipeParams, minimums?: FlowerMinimums) {
  return JSON.stringify([1, params, minimums ?? {}]);
}

export function flowerSeconds(value: unknown): number {
  return typeof value === 'number' && Number.isInteger(value) &&
    value >= MIN_FLOWER_SECONDS && value <= MAX_FLOWER_SECONDS ? value : DEFAULT_FLOWER_SECONDS;
}

export function loadFlowerSeconds(): number {
  try {
    const raw = localStorage.getItem(FLOWER_SECONDS_KEY);
    if (raw && /^\d+$/.test(raw)) return flowerSeconds(Number(raw));
  } catch {
    // 禁用本地存储时仍可在本次会话内调整。
  }
  return DEFAULT_FLOWER_SECONDS;
}
