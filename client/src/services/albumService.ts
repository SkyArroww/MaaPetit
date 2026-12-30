import { create } from 'zustand';
import { invoke } from '@tauri-apps/api/core';
import { randomUUID } from '@/utils/randomUUID';
import {
  ALBUM_SECTIONS,
  commitAlbumSync,
  CREATURE_TABS,
  knowsDishAccount,
  livingSectionOf,
  loadLivingNames,
  readCreatureCounts,
  resolveAlbumItemId,
  type CreatureTab,
  partOfPlan,
  planAlbumSync,
  prepareDishProgress,
  setDishProgressStorage,
  unmarkStale,
  type AlbumResults,
  type AlbumSectionKey,
  type AlbumStale,
  type AlbumSyncPlan,
  type AlbumSuggestion,
  type AlbumTab,
} from '@/utils/albumProgress';
import { recallChoices, rememberChoices } from '@/utils/albumCorrections';
import { askableMarks, keepMarks, takeMarks, type MarksAtStart } from '@/utils/albumMarks';
import { apiGet } from '@/utils/backendApi';
import i18n from '@/i18n';
import { loggers } from '@/utils/logger';
import { isTauri } from '@/utils/paths';
import { maskUid } from '@/utils/uid';
import { syncCollectedIngredients } from '@/services/cuisineCollectedSync';
import { cuisineDishProgressStorage } from '@/stores/cuisineRecordStore';

// 菜品收集写进扫描时登录的账号的料理记录，和料理食谱工作台里的勾选是同一份
setDishProgressStorage(cuisineDishProgressStorage);

/** 最近一次打开的料理记录账号：菜品收集写进它，食材收集也写进它 */
let dishAccount: string | null = null;

/** 打开这个账号的料理记录，不管游戏和工作台现在是哪个账号，null 是游戏当前账号；写入前都要调用 */
async function openDishRecord(account: string | null): Promise<void> {
  dishAccount = (await prepareDishProgress(account)) ?? account;
}

/**
 * 报告里按账号存的那部分（菜品，和跟着它写的食材名单）能直接存进哪个账号；null 是说不准，要先问玩家（`pendingAccount`）。
 * 只有扫描认准了游戏里的 UID 才直接存：没读到 UID 时 `account` 只是猜的；读到别的账号、又没认准时可能是看错了；旧报告没说
 */
const savesTo = ({ account, account_certain, saveTo }: AlbumSyncReport): string | null =>
  saveTo ?? (account_certain === true && account ? account : null);

/** 打开报告里的菜品要存进的料理记录；说不准时打开的是要问玩家的那个账号的 */
async function openReportRecord(report: AlbumSyncReport): Promise<void> {
  const { account } = report;
  // 问的时候遮住了中间几位，UID 看错一位玩家也看不出来：客户端不认识的账号不拿来问，改问当前的
  await openDishRecord(savesTo(report) ?? (account && await knowsDishAccount(account) ? account : null));
}

/**
 * 补上计划里的，返回写进日志的话。先调用 `openReportRecord`。
 * 说不准存进哪个账号时，菜品留在 `pendingAccount` 里等玩家说；没有要补的菜品就不问，食材名单在工作台扫描库存前还会再写
 */
async function commitAndRecordAlbum(
  plan: AlbumSyncPlan,
  report: AlbumSyncReport,
): Promise<{ lines: string[]; pendingAccount: PendingAccount | null }> {
  const account = savesTo(report);
  const dishes = account === null ? partOfPlan(plan, 'dishes') : null;
  if (!dishes?.changes.length) {
    const message = await commitAlbumSync(plan);
    if (account !== null) await syncCollectedIngredients(account);
    return { lines: [message], pendingAccount: null };
  }
  if (dishAccount === null) throw new Error(i18n.t('album.dishRecordUnavailable'));
  const pendingAccount = { account: dishAccount, dishes };
  const shared = partOfPlan(plan, 'shared');
  const saved = shared ? [await commitAlbumSync(shared)] : [];
  return { lines: [...saved, i18n.t('album.accountToast')], pendingAccount };
}

/** 正在写入：期间不接受新的确认、扫描或选项修改 */
function albumLocked(): boolean {
  const { busy, saving } = useAlbum.getState();
  return busy || saving;
}

const INSTANCE_ID = 'arrowpetit-album-sync';
const LAST_SESSION_KEY = 'arrowpetit-album-session-v1';

export type AlbumSyncReport = {
  session?: string;
  status?: 'running' | 'succeeded' | 'failed' | 'stopped';
  sections?: AlbumSectionKey[];
  lines: string[];
  /** 扫描的是哪个账号的图鉴；认不出时没有 */
  account?: string | null;
  /** 游戏里显示的 UID 就是这个账号，不只是推测 */
  account_certain?: boolean;
  /** 说不准时玩家选了存进这个账号（`confirmAccount`），扫描写的报告里没有 */
  saveTo?: string;
  /** 这台电脑上还有别的账号的记录 */
  other_accounts?: boolean;
  results: AlbumResults | null;
  skipped?: Partial<Record<AlbumTab, number>>;
};

export interface AlbumReview {
  report: AlbumSyncReport;
  rows: AlbumSuggestion[];
  sourceResults?: AlbumResults;
  /** 见 `applyReport` */
  marks?: MarksAtStart;
}

/** 说不准是谁的图鉴，还没存的菜品，和问玩家要不要存进的账号 */
interface PendingAccount {
  account: string;
  dishes: AlbumSyncPlan;
}

type AlbumState = {
  busy: boolean;
  retrying: boolean;
  stopping: boolean;
  speed: number;
  sections: AlbumSectionKey[];
  creatureTabs: CreatureTab[];
  skipUnchanged: boolean;
  lines: string[];
  lastPlan: AlbumSyncPlan | null;
  pendingAccount: PendingAccount | null;
  /** 游戏里没有收集、等着确认取消的标记，都属于 `account` */
  pendingStale: { stale: AlbumStale[]; account: string | null } | null;
  review: AlbumReview | null;
  /** 正在取消标记，或者保存纠错框里的选择 */
  saving: boolean;
};

export const useAlbum = create<AlbumState>(() => ({
  busy: false,
  retrying: false,
  stopping: false,
  speed: 1,
  sections: ['creature', 'plant', 'dishes'],
  creatureTabs: [...CREATURE_TABS],
  skipUnchanged: false,
  lines: [],
  lastPlan: null,
  pendingAccount: null,
  pendingStale: null,
  review: null,
  saving: false,
}));

let cancellation: AbortController | null = null;

function notifyToast(kind: 'success' | 'error' | 'warning', message: string): void {
  void import('sonner').then(({ toast }) => {
    toast[kind](message);
  });
}

// Agent reports and older caches use a plain Chinese line for this recoverable error.
const OPEN_ALBUM_HOME_LINE = '请在游戏中打开万象收藏首页，保持默认分组。';

function safeReportLines(report: AlbumSyncReport | null | undefined): string[] {
  if (!Array.isArray(report?.lines)) return [];
  return report.lines
    .filter((line): line is string => typeof line === 'string')
    .map((line) => line === OPEN_ALBUM_HOME_LINE ? i18n.t('album.openHome') : line);
}

async function readAlbumReport(session: string): Promise<AlbumSyncReport | null> {
  if (isTauri()) {
    return invoke<AlbumSyncReport | null>('read_album_sync', { session });
  }
  return apiGet<AlbumSyncReport | null>(`/album-sync?session=${encodeURIComponent(session)}`);
}

/** 读扫描的最终结果，并准备好核对名字要用的物品表 */
async function readFinalReport(session: string): Promise<AlbumSyncReport | null> {
  const report = await readAlbumReport(session);
  await loadLivingNames(report?.results);
  return report;
}

/** 从家具或服饰页打开同步前选的分类；回到别的页面再打开时恢复 */
let sectionsBeforePreset: AlbumSectionKey[] | null = null;

/** 打开同步窗口时调用：家具页、服饰页（`section`）只选自己，其他页面用平时的选择 */
export function presetAlbumSections(section?: AlbumSectionKey): void {
  const { sections, pendingAccount, pendingStale } = useAlbum.getState();
  if (albumLocked() || pendingAccount || pendingStale) return;
  if (section) {
    sectionsBeforePreset ??= sections;
    useAlbum.setState({ sections: [section] });
  } else if (sectionsBeforePreset) {
    useAlbum.setState({ sections: sectionsBeforePreset });
    sectionsBeforePreset = null;
  }
}

export function toggleAlbumSection(section: AlbumSectionKey): void {
  const { sections } = useAlbum.getState();
  if (albumLocked()) return;
  const exists = sections.includes(section);
  if (exists && sections.length <= 1) return;
  const next = exists ? sections.filter((item) => item !== section) : [...sections, section];
  useAlbum.setState({ sections: next });
}

export function toggleCreatureTab(tab: CreatureTab): void {
  const { creatureTabs } = useAlbum.getState();
  if (albumLocked() || (creatureTabs.includes(tab) && creatureTabs.length === 1)) return;
  useAlbum.setState({
    creatureTabs: creatureTabs.includes(tab) ? creatureTabs.filter((key) => key !== tab) : [...creatureTabs, tab],
  });
}

// A failed task may have cached complete earlier tabs. Only present suggestions;
// do not commit a partially scanned batch.
function reviewFailedScan(report: AlbumSyncReport): void {
  if (report.status !== 'failed' || !report.results || !Object.keys(report.results).length) return;
  const rows = planAlbumSync(report.results).summaries.flatMap((summary) => summary.suggestions);
  if (rows.length) useAlbum.setState({ review: { report, rows, sourceResults: report.results } });
}

/** `marks` 是开始扫描时标着的，只问这些要不要取消。重放以前的扫描时没有：那之后可能又收集了新的，只补充 */
async function applyReport(
  report: AlbumSyncReport,
  marks?: MarksAtStart,
  sourceResults?: AlbumResults,
): Promise<void> {
  if (!report.results) throw new Error(i18n.t('album.noCache'));
  const originalResults = sourceResults ?? report.results;
  const reportLines = safeReportLines(report);
  if (
    !Object.keys(report.results).length &&
    report.status === 'succeeded' &&
    Object.keys(report.skipped ?? {}).length
  ) {
    const message = i18n.t('album.skippedAll');
    useAlbum.setState({ lines: [...reportLines, message], lastPlan: null });
    notifyToast('success', message);
    return;
  }
  const askable = marks && askableMarks(marks, report.account ?? null);
  let plan = planAlbumSync(report.results, askable);
  if (report.status === 'succeeded' && plan.totalUnmatched) {
    const hits = recallChoices(report.results, plan.summaries.flatMap((s) => s.suggestions));
    if (hits.length) {
      const results = { ...report.results };
      for (const { tab, index, label } of hits) {
        const source = results[tab]!;
        const names = [...source.names];
        names[index] = label;
        results[tab] = { ...source, names };
      }
      plan = planAlbumSync(results, askable);
      const message = i18n.t('album.recalled', { count: hits.length });
      report = { ...report, results, lines: [...reportLines, message] };
    }
  }
  await applyAlbumPlan(plan, report);
  const rows = plan.summaries.flatMap((summary) => summary.suggestions);
  useAlbum.setState({ review: rows.length ? { report, rows, sourceResults: originalResults, marks } : null });
}

export async function applyAlbumChoices(
  review: AlbumReview,
  choices: ReadonlyMap<number, string>,
  remember = false,
): Promise<void> {
  const stale = () => {
    const state = useAlbum.getState();
    return state.busy || state.review !== review;
  };
  if (stale() || useAlbum.getState().saving || !choices.size) return;
  // Copy only edited tabs. Never alter the cached scan.
  const results = { ...review.report.results };
  const selected: AlbumResults = {};
  const used = new Set<string>();
  for (const [rowIndex, label] of choices) {
    const row = review.rows[rowIndex];
    if (!row?.candidates.includes(label)) return;
    const canonical = resolveAlbumItemId(row.tab, label);
    const key = `${row.tab}:${canonical ?? label}`;
    if (used.has(key)) return;
    used.add(key);
    const tab = results[row.tab];
    if (!tab || tab.names[row.index] !== row.raw) return;
    if (review.report.status === 'failed') {
      const picked = selected[row.tab] ??= { count: 0, names: [], picked: true };
      picked.names.push(label);
      picked.count++;
      continue;
    }
    const names = [...tab.names];
    names[row.index] = label;
    results[row.tab] = { ...tab, names };
  }
  useAlbum.setState({ saving: true });
  try {
    await openReportRecord(review.report);
    if (stale()) return;
    if (review.report.status === 'failed') {
      const plan = planAlbumSync(selected);
      const { lines, pendingAccount } = await commitAndRecordAlbum(plan, review.report);
      const rows = review.rows
        .filter((_, index) => !choices.has(index))
        .map((row) => ({
          ...row,
          candidates: row.candidates.filter((candidate) => {
            const canonical = resolveAlbumItemId(row.tab, candidate);
            return !used.has(`${row.tab}:${canonical ?? candidate}`);
          }),
        }))
        .filter((row) => row.candidates.length > 0);
      useAlbum.setState((current) => ({
        lines: [...current.lines, ...lines],
        pendingAccount,
        review: rows.length ? { ...review, rows } : null,
      }));
      notifyToast(pendingAccount ? 'warning' : 'success', lines[lines.length - 1]);
      return;
    }
    const originalResults = review.sourceResults ?? review.report.results;
    // 接着现在的日志写：里面可能有刚取消了哪些标记
    const { lines } = useAlbum.getState();
    await applyReport({ ...review.report, results, lines }, review.marks, originalResults ?? undefined);
    if (remember && review.report.status === 'succeeded' && originalResults) {
      try {
        rememberChoices(originalResults, review.rows, choices);
      } catch {
        notifyToast('warning', i18n.t('album.memoryFailed'));
      }
    }
    if (useAlbum.getState().review === review) useAlbum.setState({ review: null });
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    useAlbum.setState((current) => ({ lines: [...current.lines, message] }));
    notifyToast('error', message);
  } finally {
    useAlbum.setState({ saving: false });
  }
}

export const staleCount = (stale: readonly AlbumStale[]) => stale.reduce((sum, { ids }) => sum + ids.length, 0);

export const staleNames = (stale: readonly AlbumStale[]) =>
  stale.flatMap(({ names }) => names).join(i18n.t('handbook.living.shops.separator'));

const pageName = (tabs: readonly AlbumTab[]) => i18n.t(tabs.length === 1 ? `album.${tabs[0]}`
  : livingSectionOf(tabs[0]) === 'furniture' ? 'album.sectionFurniture' : 'album.sectionClothing');

/** 玩家看到的账号，中间几位遮住 */
export const accountName = (account: string) => (account.startsWith('CN:')
  ? i18n.t('cookingWorkbench.accountUid', { uid: maskUid(account.slice(3)) })
  : i18n.t('cookingWorkbench.accountDefault'));

/** 保存要补上的，再问要不要取消游戏里没有的标记；只问肯定属于扫描的那个账号的 */
export async function applyAlbumPlan(plan: AlbumSyncPlan, report: AlbumSyncReport): Promise<void> {
  const { lines, pendingAccount } = await commitAndRecordAlbum(plan, report);
  const certain = report.account_certain === true;
  // 菜品按账号记；别的标记几个账号共用，这台电脑只有这一个账号时才肯定是它的
  const own = ({ group }: Pick<AlbumStale, 'group'>) =>
    certain && (group === 'cuisine' || report.other_accounts === false);
  const asked = plan.stale.filter(own);
  const shared = certain ? plan.stale.filter((entry) => !own(entry)) : [];
  const notices = plan.uncovered.filter(own).map(({ tabs, total, known }) =>
    i18n.t('album.staleUncovered', { page: pageName(tabs), total, known }));
  if (shared.length) notices.push(i18n.t('album.staleShared', { count: staleCount(shared) }));
  if (asked.length) notices.push(i18n.t('album.staleToast', { count: staleCount(asked) }));
  useAlbum.setState({
    lines: [...safeReportLines(report), ...lines, ...notices],
    lastPlan: plan,
    pendingAccount,
    pendingStale: asked.length ? { stale: asked, account: report.account ?? null } : null,
  });
  const nothingRead = plan.totalMatched === 0 && plan.totalMissing > 0;
  if (asked.length) notifyToast('warning', notices[notices.length - 1]);
  else notifyToast(pendingAccount || nothingRead ? 'warning' : 'success', lines[lines.length - 1]);
}

/** 把还没存的菜品存进问的那个账号，不管客户端现在是哪个；没存下时还留着，可以再点一次 */
export async function confirmAccount(): Promise<void> {
  const { pendingAccount } = useAlbum.getState();
  if (!pendingAccount || albumLocked()) return;
  const { account, dishes } = pendingAccount;
  useAlbum.setState({ saving: true });
  try {
    await openDishRecord(account);
    await commitAlbumSync(dishes);
    await syncCollectedIngredients(account);
    const line = i18n.t('album.accountSaved', { account: accountName(account) });
    // 这次扫描后来从纠错框里挑的菜也存进它，不再问
    useAlbum.setState(({ lines, review }) => ({
      lines: [...lines, line],
      pendingAccount: null,
      review: review && { ...review, report: { ...review.report, saveTo: account } },
    }));
    notifyToast('success', line);
  } catch (error) {
    const line = error instanceof Error ? error.message : String(error);
    useAlbum.setState(({ lines }) => ({ lines: [...lines, line] }));
    notifyToast('error', line);
  } finally {
    useAlbum.setState({ saving: false });
  }
}

export function declineAccount(): void {
  const { pendingAccount, saving } = useAlbum.getState();
  if (!pendingAccount || saving) return;
  useAlbum.setState(({ lines }) => ({ lines: [...lines, i18n.t('album.accountSkipped')], pendingAccount: null }));
}

/** 取消那些游戏里没有收集的标记 */
export async function confirmStale(): Promise<void> {
  const { pendingStale } = useAlbum.getState();
  if (!pendingStale || albumLocked()) return;
  useAlbum.setState({ saving: true });
  let line: string;
  try {
    await openDishRecord(pendingStale.account);
    await unmarkStale(pendingStale.stale);
    await syncCollectedIngredients(dishAccount);
    const message = i18n.t('album.staleDone', { count: staleCount(pendingStale.stale) });
    // 点错了可以照着标回来
    line = `${message}\n${staleNames(pendingStale.stale)}`;
    loggers.app.info(`${i18n.t('album.task')}：${line}`);
    notifyToast('success', message);
  } catch (error) {
    line = error instanceof Error ? error.message : String(error);
    notifyToast('error', line);
  }
  useAlbum.setState((state) => ({ lines: [...state.lines, line], pendingStale: null, saving: false }));
}

export function keepStale(): void {
  const { pendingStale, saving } = useAlbum.getState();
  if (!pendingStale || saving) return;
  try {
    keepMarks(pendingStale.stale, pendingStale.account);
  } catch {
    /* 记不下来，下次同步会再问 */
  }
  useAlbum.setState((state) => ({ lines: [...state.lines, i18n.t('album.staleKept')], pendingStale: null }));
}

export async function retryAlbum(): Promise<void> {
  if (albumLocked()) return;
  useAlbum.setState({ busy: true, retrying: true, pendingAccount: null, pendingStale: null, review: null, lastPlan: null });
  try {
    let session: string | null = null;
    try {
      session = localStorage.getItem(LAST_SESSION_KEY);
    } catch {
      session = null;
    }
    const report = session ? await readFinalReport(session) : null;
    if (!report?.results) throw new Error(i18n.t('album.noCache'));
    await openReportRecord(report);
    if (report.status === 'running') {
      const reportLines = safeReportLines(report);
      if (reportLines.length) useAlbum.setState({ lines: reportLines });
      throw new Error(i18n.t('album.failed'));
    }
    await applyReport(report);
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    useAlbum.setState((state) => ({ lines: [...state.lines, message] }));
    notifyToast('error', message);
  } finally {
    useAlbum.setState({ busy: false, retrying: false });
  }
}

export function stopAlbum(): void {
  if (!cancellation) return;
  useAlbum.setState({ stopping: true });
  cancellation.abort();
}

export async function startAlbum(): Promise<void> {
  if (cancellation || albumLocked()) return;
  const { speed, sections, creatureTabs, skipUnchanged } = useAlbum.getState();
  if (!sections.length || (sections.includes('creature') && !creatureTabs.length)) return;
  const tabs = ALBUM_SECTIONS.filter(({ key }) => sections.includes(key))
    .flatMap<AlbumTab>(({ key, tabs: all }) => (key === 'creature' ? creatureTabs : all));
  const options = {
    tabs,
    ...(sections.includes('creature') && skipUnchanged ? { known_counts: readCreatureCounts() } : {}),
  };

  const session = randomUUID().replace(/-/g, '');
  cancellation = new AbortController();
  const signal = cancellation.signal;
  const onGlobalStop = () => stopAlbum();
  if (typeof document !== 'undefined') {
    document.addEventListener('mxu-stop-tasks', onGlobalStop);
  }
  useAlbum.setState({
    busy: true,
    retrying: false,
    stopping: false,
    review: null,
    lastPlan: null,
    pendingAccount: null,
    pendingStale: null,
    lines: [i18n.t('album.connecting')],
  });

  let reading = false;
  let finished = false;
  const pollStatus = async () => {
    if (reading || finished || signal.aborted) return;
    reading = true;
    try {
      const report = await readAlbumReport(session);
      if (report && !finished && !signal.aborted) {
        useAlbum.setState({ lines: safeReportLines(report) });
      }
    } catch {
      /* Next poll or final read will retry. */
    } finally {
      reading = false;
    }
  };

  try {
    const marks = await takeMarks().catch(() => undefined);
    const { runWorkbenchTask } = await import('./workbenchTask');
    await runWorkbenchTask({
      instanceId: INSTANCE_ID,
      taskName: 'album_sync',
      label: i18n.t('album.task'),
      entry: 'ArrowPetit_AlbumScanNext',
      params: { session, speed, ...options },
      signal,
      allowWeb: true,
      pollIntervalMs: 750,
      onStarted: () => {
        try {
          localStorage.setItem(LAST_SESSION_KEY, session);
        } catch {
          /* Ignore storage quota or private-mode restriction when persisting last session id. */
        }
      },
      poll: pollStatus,
      failureDetail: async () => {
        finished = true;
        const report = await readFinalReport(session).catch(() => null);
        if (report && !signal.aborted) {
          // 失败时可能还会在纠错框里保存部分菜品，先加载料理记录（保存时会再打开一次）
          await openReportRecord(report);
          reviewFailedScan(report);
        }
        const lines = safeReportLines(report);
        if (lines.length) {
          useAlbum.setState({ lines });
          if (report?.status === 'failed') {
            return lines[lines.length - 1] || i18n.t('album.failed');
          }
        }
        return i18n.t('album.failed');
      },
      onSuccess: async () => {
        finished = true;
        const report = await readFinalReport(session);
        if (signal.aborted) throw new Error(i18n.t('album.stopped'));
        const lines = safeReportLines(report);
        if (report) useAlbum.setState({ lines });
        if (!report?.results || report.status !== 'succeeded') throw new Error(i18n.t('album.failed'));
        await openReportRecord(report);
        if (signal.aborted) throw new Error(i18n.t('album.stopped'));
        await applyReport(report, marks);
      },
      onError: (message, aborted) => {
        finished = true;
        const line = aborted ? i18n.t('album.stopped') : message;
        useAlbum.setState((state) => ({
          lines: state.lines[state.lines.length - 1] === line ? state.lines : [...state.lines, line],
        }));
      },
    });
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    useAlbum.setState((state) => ({
      lines: state.lines[state.lines.length - 1] === message ? state.lines : [...state.lines, message],
    }));
    notifyToast('error', message);
  } finally {
    finished = true;
    if (typeof document !== 'undefined') {
      document.removeEventListener('mxu-stop-tasks', onGlobalStop);
    }
    cancellation = null;
    useAlbum.setState({ busy: false, retrying: false, stopping: false });
  }
}
