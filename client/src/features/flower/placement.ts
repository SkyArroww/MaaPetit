import { useEffect, useState } from 'react';
import { useTranslation } from 'react-i18next';
import type { TFunction } from 'i18next';
import { uiLanguage } from '@/i18n';
import { invoke } from '@tauri-apps/api/core';
import { toast } from 'sonner';
import { create } from 'zustand';
import { FLOWER_INSTANCE_ID, trackFlowerProgress } from '@/services/flowerPlacementProgress';
import { runWorkbenchTask } from '@/services/workbenchTask';
import { mergeFlowerScan, type FlowerInventory } from '@/utils/flowerBoard';

export const usePlacement = create<{
  active: AbortController | null;
  message: string;
  scan: Record<string, unknown> | null;
  report?: { at: string; count: number; unknown: number };
}>(() => ({ active: null, message: '', scan: null }));

// Apply the completed scan to the latest board, even if the user switched tabs during the task.
export function useFlowerScan(
  open: boolean, inventory: FlowerInventory, apply: (next: FlowerInventory, seen: string[]) => void,
) {
  const { t, i18n } = useTranslation();
  const scan = usePlacement(state => state.scan);
  // 重开时库存、预留和收集状态在同一轮 effect 中重载。等它们提交后再合并待处理的扫描。
  const [wasOpen, setWasOpen] = useState(open);
  useEffect(() => { setWasOpen(open); }, [open]);
  useEffect(() => {
    if (!open || !wasOpen || !scan || usePlacement.getState().scan !== scan) return;
    const { next, seen, capped } = mergeFlowerScan(inventory, scan);
    usePlacement.setState({ scan: null });
    if (!seen.length) {
      toast.error(t('flowerWorkbench.placement.noResult'));
      return;
    }
    apply(next, seen);
    const message = t('flowerWorkbench.placement.synced', { count: seen.length });
    usePlacement.setState({ message });
    toast.success(message);
    if (capped.length) {
      const names = new Intl.ListFormat(uiLanguage(i18n.language), { type: 'unit' }).format(capped);
      toast.warning(t('flowerWorkbench.placement.capped', { names }));
    }
  }, [open, wasOpen, inventory, apply, scan, t, i18n.language]);
}

export async function startFlowerTask(label: string, params: Record<string, unknown>, onSuccess?: () => Promise<void>) {
  if (usePlacement.getState().active) return;
  const active = new AbortController();
  const stop = () => active.abort();
  usePlacement.setState({ active, message: '' });
  const { unsubscribe, failureDetail } = trackFlowerProgress(message => usePlacement.setState({ message }));
  document.addEventListener('mxu-stop-tasks', stop);
  try {
    await runWorkbenchTask({
      instanceId: FLOWER_INSTANCE_ID, taskName: 'flower_placement', label,
      entry: 'ArrowPetit_FlowerPlacement', signal: active.signal, params, onSuccess,
      failureDetail,
    });
  } finally {
    document.removeEventListener('mxu-stop-tasks', stop);
    unsubscribe();
    usePlacement.setState({ active: null, ...(active.signal.aborted ? { message: '' } : {}) });
  }
}

export function scanFlowers(t: TFunction) {
  const id = String(Date.now());
  void startFlowerTask(t('flowerWorkbench.placement.check'), { mode: 'scan', scan_id: id }, async () => {
    const raw = await invoke<string>('read_local_file', { filename: 'config/flower_scan.json' });
    const data = JSON.parse(raw);
    if (data?.id !== id || !data.counts || typeof data.counts !== 'object') {
      throw new Error(t('flowerWorkbench.placement.noResult'));
    }
    if (!usePlacement.getState().active?.signal.aborted) usePlacement.setState({
      scan: data.counts,
      report: { at: new Date().toLocaleString(), count: Object.keys(data.counts).length,
        unknown: Number.isSafeInteger(data.unreadable) ? data.unreadable : 0 },
    });
  });
}
