import { useExplorationStore } from '@/services/explorationService';
import { useState, useEffect } from 'react';
import { useAppStore } from '@/stores/appStore';
import { isDebugVersion } from '@/services/updateService';
import {
  checkForSilentUpdate,
  MANDATORY_AUTO_UPDATE_INTERVAL_MINUTES,
  scheduleAutoUpdateChecks,
  tryAutoInstallUpdate,
} from '@/services/silentUpdater';
import { isTauri } from '@/utils/windowUtils';
import type { AppBindings } from './useAppBindings';

export function useAutoInstallOnIdle(bindings: AppBindings) {
  const { projectInterface, loadingState } = bindings;
  const [updateStartupReady, setUpdateStartupReady] = useState(false);

  useEffect(() => {
    if (
      !updateStartupReady
      || loadingState !== 'success'
      || !isTauri()
      || projectInterface?.auto_update_ui === false
      || import.meta.env.DEV
      || isDebugVersion(projectInterface?.version)
    ) {
      return;
    }

    // useAppStartup 先处理缓存包，再决定是否领取一次性的桌面启动队列。
    // 提前订阅会在恢复 completed 时抢先安装，让启动流程跳过等待。
    const stopChecks = scheduleAutoUpdateChecks(
      () => checkForSilentUpdate(),
      MANDATORY_AUTO_UPDATE_INTERVAL_MINUTES,
    );

    const unsubApp = useAppStore.subscribe((state, prev) => {
      const wasRunning = prev.instances.some((i) => i.isRunning);
      const nowRunning = state.instances.some((i) => i.isRunning);
      const downloadJustCompleted =
        prev.downloadStatus !== 'completed' && state.downloadStatus === 'completed';
      if ((wasRunning && !nowRunning) || downloadJustCompleted) {
        void tryAutoInstallUpdate();
      }
    });
    const unsubExploration = useExplorationStore.subscribe((state, prev) => {
      const wasBusy = prev.status === 'running' || prev.status === 'starting' || prev.status === 'stopping';
      const nowBusy = state.status === 'running' || state.status === 'starting' || state.status === 'stopping';
      if (wasBusy && !nowBusy) {
        void tryAutoInstallUpdate();
      }
    });
    // 兜底覆盖钓鱼/窗口保留等非 Store 繁忙态释放后的自动安装
    const idlePoll = window.setInterval(() => {
      const state = useAppStore.getState();
      if (state.downloadStatus === 'completed' && state.installStatus === 'idle') {
        void tryAutoInstallUpdate();
      }
    }, 3000);
    return () => {
      stopChecks();
      unsubApp();
      unsubExploration();
      window.clearInterval(idlePoll);
    };
  }, [updateStartupReady, loadingState, projectInterface?.version, projectInterface?.auto_update_ui]);
  return setUpdateStartupReady;
}
