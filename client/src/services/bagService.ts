/** 「扫描背包」：读游戏背包的各个页签，把件数存进当前账号的背包，在图鉴里显示并标成已收集；其中的食材更新料理「库存」 */
import { create } from 'zustand';
import { invoke } from '@tauri-apps/api/core';
import i18n from '@/i18n';
import { loadLivingCatalogs, markCollected } from '@/utils/albumProgress';
import { apiGet } from '@/utils/backendApi';
import { BAG_SECTIONS, bagShelves, collectedInBag, countBag, type BagResults, type BagSectionId, type BagShelves } from '@/utils/bagLiving';
import { loggers } from '@/utils/logger';
import { isTauri } from '@/utils/paths';
import { randomUUID } from '@/utils/randomUUID';
import { fetchBackpack, saveBackpackScan, type BackpackView } from './backpackService';
import { watchJournal } from './hostClient';

const INSTANCE_ID = 'arrowpetit-bag-scan';

interface BagReport {
  status?: 'running' | 'succeeded' | 'failed' | 'stopped';
  lines?: unknown;
  /** 扫描的是哪个账号的背包，扫描开始时就定下 */
  account?: string | null;
  results?: BagResults | null;
}

interface BagState {
  busy: boolean;
  stopping: boolean;
  sections: BagSectionId[];
  lines: string[];
  shelves: BagShelves;
  /** 存过的件数读不出来 */
  loadFailed: boolean;
}

export const useBag = create<BagState>(() => ({
  busy: false,
  stopping: false,
  sections: ['furniture'],
  lines: [],
  shelves: {},
  loadFailed: false,
}));

let cancellation: AbortController | null = null;
let unwatch: (() => void) | null = null;
/** 读和存按发出的先后编号，只用最后发出的那次的结果 */
let requests = 0;

function show(request: number, { sections, ingredients }: BackpackView): void {
  if (request === requests) useBag.setState({ shelves: bagShelves(sections, ingredients), loadFailed: false });
}

/** 读出当前账号存过的件数；之后别处存了新的会自动重读 */
export async function loadBagShelves(): Promise<void> {
  unwatch ??= watchJournal('cuisine-record-changed', () => void loadBagShelves());
  const request = ++requests;
  try {
    show(request, await fetchBackpack());
  } catch (error) {
    loggers.app.warn('读取背包记录失败:', error);
    if (request === requests) useBag.setState({ loadFailed: true });
  }
}

/** 加一行进度；和上一行相同时不重复 */
function addLine(line: string): void {
  useBag.setState(({ lines }) => ({ lines: lines[lines.length - 1] === line ? lines : [...lines, line] }));
}

function notifyToast(kind: 'success' | 'error', message: string): void {
  void import('sonner').then(({ toast }) => toast[kind](message));
}

const linesOf = (report: BagReport | null): string[] =>
  Array.isArray(report?.lines) ? report.lines.filter((line): line is string => typeof line === 'string') : [];

function readBagReport(session: string): Promise<BagReport | null> {
  return isTauri()
    ? invoke<BagReport | null>('read_bag_scan', { session })
    : apiGet<BagReport | null>(`/bag-scan?session=${encodeURIComponent(session)}`);
}

/** 打开窗口时只选当前页面的那一类 */
export function presetBagSection(section: BagSectionId): void {
  if (!cancellation) useBag.setState({ sections: [section] });
}

export function toggleBagSection(section: BagSectionId): void {
  const { sections } = useBag.getState();
  if (cancellation || (sections.includes(section) && sections.length === 1)) return;
  useBag.setState({
    sections: BAG_SECTIONS.filter((key) => (key === section ? !sections.includes(key) : sections.includes(key))),
  });
}

export function stopBagScan(): void {
  if (!cancellation) return;
  useBag.setState({ stopping: true });
  cancellation.abort();
}

/** 把报告里读完的几类存进扫描时登录的账号，并把其中的生物、家具和服装标成已收集；一类也没有时什么都不做 */
async function keepResults(report: BagReport | null): Promise<void> {
  if (!report?.results || !Object.keys(report.results).length) return;
  const living = (['furniture', 'clothing'] as const).filter((section) => report.results?.[section]);
  await loadLivingCatalogs(living);
  const found = countBag(report.results);
  if (!found || !report.account) throw new Error(i18n.t('bag.invalid'));
  try {
    const request = ++requests;
    const view = await saveBackpackScan(report.account, found.sections, found.ingredients);
    if (view.active_key === null || view.active_key === view.selected_key) show(request, view);
    else {
      // 扫描后换了账号：页面显示的是现在的账号，不能换成刚存下的这份
      // 图鉴的收集进度不分账号，另一个账号的东西不往里标
      addLine(i18n.t('bag.otherAccount'));
      void loadBagShelves();
      return;
    }
  } catch (error) {
    loggers.app.warn('保存背包记录失败:', error);
    throw new Error(i18n.t('bag.saveFailed'));
  }
  try {
    const added = collectedInBag(found).reduce((sum, [group, ids]) => sum + markCollected(group, ids), 0);
    if (added) addLine(i18n.t('bag.collected', { count: added }));
  } catch (error) {
    loggers.app.warn('标记背包里的物品为已收集失败:', error);
    throw new Error(i18n.t('bag.collectFailed'));
  }
}

export async function startBagScan(): Promise<void> {
  if (cancellation) return;
  const { sections } = useBag.getState();
  const session = randomUUID().replace(/-/g, '');
  const controller = new AbortController();
  cancellation = controller;
  const { signal } = controller;
  if (typeof document !== 'undefined') document.addEventListener('mxu-stop-tasks', stopBagScan);
  useBag.setState({ busy: true, stopping: false, lines: [i18n.t('bag.connecting')] });

  let reading = false;
  let finished = false;
  const poll = async () => {
    if (reading || finished || signal.aborted) return;
    reading = true;
    try {
      const lines = linesOf(await readBagReport(session));
      if (lines.length && !finished && !signal.aborted) useBag.setState({ lines });
    } catch {
      /* 下一次轮询或结束时再读 */
    } finally {
      reading = false;
    }
  };

  try {
    const { runWorkbenchTask } = await import('./workbenchTask');
    await runWorkbenchTask({
      instanceId: INSTANCE_ID,
      taskName: 'bag_scan',
      label: i18n.t('bag.task'),
      entry: 'ArrowPetit_BagScanNext',
      params: { session, tabs: sections },
      signal,
      allowWeb: true,
      pollIntervalMs: 750,
      poll,
      failureDetail: async () => {
        finished = true;
        const report = await readBagReport(session).catch(() => null);
        const lines = linesOf(report);
        if (lines.length) useBag.setState({ lines });
        // 后一类失败时，前一类已经整页读完，照样存下
        if (!signal.aborted) await keepResults(report);
        return (report?.status === 'failed' && lines[lines.length - 1]) || i18n.t('bag.failed');
      },
      onSuccess: async () => {
        finished = true;
        const report = await readBagReport(session);
        if (signal.aborted) throw new Error(i18n.t('bag.stopped'));
        const lines = linesOf(report);
        if (lines.length) useBag.setState({ lines });
        // 一类也没有读到时没有东西可存，不能说成已保存
        if (report?.status !== 'succeeded' || !Object.keys(report.results ?? {}).length) throw new Error(i18n.t('bag.failed'));
        await keepResults(report);
        const message = i18n.t('bag.saved');
        addLine(message);
        notifyToast('success', message);
      },
      onError: (message, aborted) => {
        finished = true;
        addLine(aborted ? i18n.t('bag.stopped') : message);
      },
    });
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    addLine(message);
    notifyToast('error', message);
  } finally {
    finished = true;
    if (typeof document !== 'undefined') document.removeEventListener('mxu-stop-tasks', stopBagScan);
    cancellation = null;
    useBag.setState({ busy: false, stopping: false });
  }
}
