import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { setLanguage } from '@/i18n';
import { CUISINE_RECIPES } from '@/utils/cuisineRecipes';

const mocks = vi.hoisted(() => ({
  toastSuccess: vi.fn(),
  toastError: vi.fn(),
  toastWarning: vi.fn(),
  isTauri: vi.fn(() => false),
  apiGet: vi.fn(),
  invoke: vi.fn(),
  focusWindow: vi.fn(async () => {}),
  reserveDailyWindow: vi.fn(async () => vi.fn()),
  dailyWindowReserved: vi.fn(() => false),
  syncDisplayProfile: vi.fn(async () => 'Windowed16x9'),
  stopInstanceTasks: vi.fn(async () => true),
  startGlobalCallbackListener: vi.fn(async () => {}),
  waitForCtrlResult: vi.fn(async () => 'succeeded'),
  waitForResResult: vi.fn(async () => 'succeeded'),
  waitForTaskResult: vi.fn(),
  connectPreferredController: vi.fn(async () => ({
    config: { type: 'Win32' },
    deviceName: 'GameWindow',
    targetType: 'win32',
  })),
  resolvePreferredController: vi.fn(() => ({ name: 'Win32', type: 'Win32' })),
  requiresUnlockedWorkstation: vi.fn(() => false),
  computeResourcePaths: vi.fn(() => ['resource']),
  generateTaskPipelineOverride: vi.fn(() => '[]'),
  buildPiEnvVars: vi.fn(() => ({})),
  maaService: {
    isWorkstationLocked: vi.fn(async () => false),
    getAllStates: vi.fn(async () => ({ instances: {} })),
    init: vi.fn(async () => {}),
    createInstance: vi.fn(async () => {}),
    beginManual: vi.fn(async () => 'run-album-42'),
    keepPreparationAlive: vi.fn(() => vi.fn()),
    connectController: vi.fn(async () => 101),
    loadResource: vi.fn(async () => [201]),
    startTasks: vi.fn(async () => [301]),
    destroyInstance: vi.fn(async () => {}),
  },
  appState: {
    instances: [],
    activeInstanceId: null,
    selectedController: {},
    projectInterface: {
      interface_version: 2,
      name: 'ArrowPetit',
      controller: [{ name: 'Win32', type: 'Win32' }],
      resource: [{ name: 'Base', path: ['resource'] }],
      task: [],
      agent: [],
    },
    hdrCaptureMode: 'auto',
    hdrBrightness: 100,
    maaInitialized: true,
    basePath: '',
    language: 'zh-CN',
    maaVersion: '5.0.0',
    interfaceTranslations: {},
    globalOptionValues: {},
    tcpCompatMode: false,
    registerCtrlIdName: vi.fn(),
    registerEntryTaskName: vi.fn(),
    registerTaskIdName: vi.fn(),
  },
}));

vi.mock('sonner', () => ({
  toast: {
    success: mocks.toastSuccess,
    error: mocks.toastError,
    warning: mocks.toastWarning,
  },
}));
vi.mock('@tauri-apps/api/core', () => ({ invoke: mocks.invoke }));
vi.mock('@/utils/paths', () => ({ isTauri: mocks.isTauri }));
vi.mock('@/utils/backendApi', () => ({ apiGet: mocks.apiGet }));
vi.mock('@/utils/windowUtils', () => ({ focusWindow: mocks.focusWindow }));
vi.mock('../src/services/explorationService', () => ({
  reserveDailyWindow: mocks.reserveDailyWindow,
  dailyWindowReserved: mocks.dailyWindowReserved,
}));
vi.mock('../src/services/displayProfileService', () => ({
  syncDisplayProfile: mocks.syncDisplayProfile,
}));
vi.mock('../src/services/taskStopService', () => ({
  stopInstanceTasks: mocks.stopInstanceTasks,
}));
vi.mock('../src/services/maaService', () => ({
  maaService: mocks.maaService,
}));
vi.mock('@/stores/appStore', () => ({
  useAppStore: { getState: () => mocks.appState },
}));
vi.mock('@/components/connection/callbackCache', () => ({
  startGlobalCallbackListener: mocks.startGlobalCallbackListener,
  waitForCtrlResult: mocks.waitForCtrlResult,
  waitForResResult: mocks.waitForResResult,
  waitForTaskResult: mocks.waitForTaskResult,
}));
vi.mock('@/utils/controller', () => ({
  connectPreferredController: mocks.connectPreferredController,
  resolvePreferredController: mocks.resolvePreferredController,
  requiresUnlockedWorkstation: mocks.requiresUnlockedWorkstation,
}));
vi.mock('@/utils/resourcePath', () => ({
  computeResourcePaths: mocks.computeResourcePaths,
}));
vi.mock('@/utils/pipelineOverride', () => ({
  generateTaskPipelineOverride: mocks.generateTaskPipelineOverride,
}));
vi.mock('@/utils/piEnv', () => ({
  buildPiEnvVars: mocks.buildPiEnvVars,
}));
const ingredientSync = vi.hoisted(() => ({ calls: [] as (string | null)[] }));
vi.mock('@/services/cuisineCollectedSync', () => ({
  syncCollectedIngredients: async (accountKey: string | null = null) => {
    ingredientSync.calls.push(accountKey);
    return true;
  },
}));

import {
  applyAlbumChoices,
  applyAlbumPlan,
  confirmStale,
  keepStale,
  presetAlbumSections,
  retryAlbum,
  startAlbum,
  stopAlbum,
  toggleAlbumSection,
  toggleCreatureTab,
  useAlbum,
} from '@/services/albumService';
import { clearCorrections, correctionCount, recallChoices } from '@/utils/albumCorrections';
import { askableMarks, takeMarks } from '@/utils/albumMarks';
import {
  CLOTHING_TABS,
  FURNITURE_TABS,
  planAlbumSync,
  readCreatureCounts,
  setDishProgressStorage,
  type DishProgressStorage,
} from '@/utils/albumProgress';
import { furnitureCatalog } from '@/utils/furnitureCatalog';
import { creatures } from '@/utils/handbookCreatures';

class MemoryStorage implements Storage {
  private readonly store = new Map<string, string>();
  get length() { return this.store.size; }
  clear() { this.store.clear(); }
  getItem(key: string) { return this.store.get(key) ?? null; }
  key(index: number) { return [...this.store.keys()][index] ?? null; }
  removeItem(key: string) { this.store.delete(key); }
  setItem(key: string, value: string) { this.store.set(key, String(value)); }
}

const sampleDishes = CUISINE_RECIPES.slice(0, 2);
const DISHES = 'arrowpetit-cuisine-owned-v1';
/** The agent's word whose album it read: this account, the only one known here. */
const MINE = { account: 'CN:100001', account_certain: true, other_accounts: false };
/** A page read to its end. The total is as large as any list of the handbook. */
const page = (...names: string[]) => ({ count: names.length, total: 2000, names });

describe('albumService lifecycle', () => {
  let storage: MemoryStorage;

  beforeEach(() => {
    setLanguage('zh-CN');
    vi.clearAllMocks();
    storage = new MemoryStorage();
    vi.stubGlobal('localStorage', storage);
    // 菜品收集实际写进料理记录（见 cuisineRecordStore.test.ts）；这里用内存代替，只测同步流程
    setDishProgressStorage({
      marks: async () => new Map([[MINE.account, storage.getItem(DISHES)]]),
      prepare: async (account) => account ?? MINE.account,
      getItem: (key) => storage.getItem(key),
      setItem: (key, value) => storage.setItem(key, value),
    });
    ingredientSync.calls.length = 0;
    vi.stubGlobal('window', {
      setInterval: vi.fn(() => 1),
      clearInterval: vi.fn(),
      dispatchEvent: vi.fn(),
    });
    useAlbum.setState({
      busy: false,
      retrying: false,
      stopping: false,
      speed: 1,
      sections: ['dishes'],
      creatureTabs: ['fish', 'land', 'star'],
      skipUnchanged: false,
      lines: [],
      lastPlan: null,
      pendingAccount: null,
      pendingStale: null,
      review: null,
      saving: false,
    });
    mocks.appState.globalOptionValues = {};
    mocks.appState.maaVersion = '5.0.0';
    mocks.stopInstanceTasks.mockResolvedValue(true);
    mocks.isTauri.mockReturnValue(false);
  });

  afterEach(() => {
    setLanguage('en-US');
    vi.unstubAllGlobals();
  });

  function sentParams() {
    const [, tasks] = mocks.maaService.startTasks.mock.calls[0] as unknown as [string, { pipeline_override: string }[]];
    const overrides = JSON.parse(tasks[0].pipeline_override);
    return overrides[overrides.length - 1].ArrowPetit_AlbumScanNext.custom_action_param;
  }

  it('counts unique known IDs by tab and handles a fully skipped scan without writing', async () => {
    const insect = creatures.find((item) => item.kind === 'insect')!;
    const raw = JSON.stringify([insect.id, insect.id, 'unknown']);
    storage.setItem('arrowpetit-creature-owned-v1', raw);
    useAlbum.setState({ sections: ['creature'], skipUnchanged: true });
    toggleCreatureTab('fish');
    toggleCreatureTab('star');
    toggleCreatureTab('land'); // Cannot deselect the last tab.
    mocks.waitForTaskResult.mockResolvedValueOnce('succeeded');
    mocks.apiGet.mockResolvedValue({ status: 'succeeded', lines: [], results: {}, skipped: { land: 1 } });
    await startAlbum();
    expect(sentParams().tabs).toEqual(['land']);
    expect(sentParams().known_counts).toEqual(readCreatureCounts());
    expect(readCreatureCounts()).toMatchObject({ fish: { owned: 0 }, land: { owned: 1 }, star: { owned: 0 } });
    expect(storage.getItem('arrowpetit-creature-owned-v1')).toBe(raw);
    expect(useAlbum.getState().lastPlan).toBeNull();
    expect(mocks.toastError).not.toHaveBeenCalled();
    await vi.waitFor(() => expect(mocks.toastSuccess).toHaveBeenCalledOnce());
  });

  it('leaves unselected tabs alone on a partial scan and its replay with mixed-script OCR', async () => {
    const key = 'arrowpetit-creature-owned-v1';
    const insect = creatures.find((item) => item.kind === 'insect')!;
    const fish = creatures.find((item) => item.names['zh-CN'] === '银鲳')!;
    storage.setItem(key, JSON.stringify([insect.id]));
    useAlbum.setState({ sections: ['creature'], creatureTabs: ['fish'] });
    mocks.waitForTaskResult.mockResolvedValueOnce('succeeded');
    mocks.apiGet.mockResolvedValue({ status: 'succeeded', lines: [], ...MINE, results: { fish: page('银鯧') } });

    for (const run of [startAlbum, retryAlbum]) {
      await run();
      expect(JSON.parse(storage.getItem(key)!)).toEqual([insect.id, fish.id]);
      expect(useAlbum.getState().pendingStale).toBeNull();
    }
    expect(sentParams()).toMatchObject({ tabs: ['fish'] });
    expect(sentParams().known_counts).toBeUndefined();
    expect(useAlbum.getState().lastPlan?.totalAdded).toBe(0);
  });

  it('never presents a report that is still running as success', async () => {
    useAlbum.setState({ sections: ['creature'] });
    mocks.waitForTaskResult.mockResolvedValueOnce('failed');
    mocks.apiGet.mockResolvedValue({ status: 'running', lines: ['OCR in progress'], results: {} });
    await startAlbum();
    expect(useAlbum.getState().lines).toHaveLength(2);
    expect(mocks.toastError).toHaveBeenCalledOnce();
  });

  it('sends every tab of the chosen sections', async () => {
    mocks.waitForTaskResult.mockResolvedValue('succeeded');
    mocks.apiGet.mockResolvedValue({ status: 'succeeded', lines: [], results: { crop: { count: 0, names: [] } } });
    useAlbum.setState({ sections: ['clothing', 'plant', 'creature'], creatureTabs: ['star', 'fish'] });
    await startAlbum();
    expect(sentParams().tabs).toEqual(['star', 'fish', 'crop', 'flower', ...CLOTHING_TABS]);
    mocks.maaService.startTasks.mockClear();
    useAlbum.setState({ sections: ['furniture'] });
    await startAlbum();
    expect(sentParams().tabs).toEqual(FURNITURE_TABS);
  });

  it('saves furniture from a scan and from its replay', async () => {
    const [first, second] = furnitureCatalog.items;
    storage.setItem(furnitureCatalog.progressKey, JSON.stringify([String(second.id)]));
    useAlbum.setState({ sections: ['furniture'] });
    mocks.waitForTaskResult.mockResolvedValueOnce('succeeded');
    mocks.apiGet.mockResolvedValue({ status: 'succeeded', lines: [], results: { 'furniture-other': { count: 1, names: [first.name] } } });
    for (const run of [startAlbum, retryAlbum]) {
      await run();
      expect(JSON.parse(storage.getItem(furnitureCatalog.progressKey)!)).toEqual([String(second.id), String(first.id)]);
    }
    expect(mocks.toastError).not.toHaveBeenCalled();
  });

  it('asks about the marks the game does not have, once a correction completes the section', async () => {
    const id = (name: string) => String(furnitureCatalog.items.find((item) => item.name === name)!.id);
    const saved = () => JSON.parse(storage.getItem(furnitureCatalog.progressKey)!);
    storage.setItem(furnitureCatalog.progressKey, JSON.stringify([id('灿烂月亮椅'), id('布艺小方凳')]));
    useAlbum.setState({ sections: ['furniture'] });
    mocks.waitForTaskResult.mockResolvedValue('succeeded');
    mocks.apiGet.mockResolvedValue({ status: 'succeeded', lines: [], ...MINE, results: {
      ...Object.fromEntries(FURNITURE_TABS.map((tab) => [tab, page()])),
      'furniture-living': page('布艺小方凳'),
      'furniture-other': page('新生活甲色矮柜'),
    } });
    await startAlbum();
    const review = useAlbum.getState().review!;
    expect([...review.rows[0].candidates].sort()).toEqual(['新生活浅色矮柜', '新生活深色矮柜'].sort());
    expect(useAlbum.getState().pendingStale).toBeNull();

    await applyAlbumChoices(review, new Map([[0, '新生活深色矮柜']]));
    expect(saved()).toEqual([id('灿烂月亮椅'), id('布艺小方凳'), id('新生活深色矮柜')]);
    expect(useAlbum.getState().pendingStale?.stale).toMatchObject([{ names: ['灿烂月亮椅'] }]);
    keepStale();
    expect(useAlbum.getState()).toMatchObject({ review: null, pendingStale: null });
    expect(saved()).toHaveLength(3);

    // A replay of the same scan may be older than what was collected since: it only adds.
    await retryAlbum();
    expect(useAlbum.getState().pendingStale).toBeNull();
    await applyAlbumChoices(useAlbum.getState().review!, new Map([[0, '新生活深色矮柜']]));
    expect(useAlbum.getState().pendingStale).toBeNull();

    storage.removeItem('arrowpetit-album-kept-v1'); // as if it had not been answered yet
    await startAlbum();
    await applyAlbumChoices(useAlbum.getState().review!, new Map([[0, '新生活深色矮柜']]));
    await confirmStale();
    expect(saved()).toEqual([id('布艺小方凳'), id('新生活深色矮柜')]);
    expect(useAlbum.getState()).toMatchObject({ pendingStale: null, saving: false });
  });

  it('selects only its own section on a living page and the earlier choice elsewhere', () => {
    useAlbum.setState({ sections: ['plant', 'dishes'] });
    presetAlbumSections('furniture');
    expect(useAlbum.getState().sections).toEqual(['furniture']);
    presetAlbumSections('clothing');
    expect(useAlbum.getState().sections).toEqual(['clothing']);
    presetAlbumSections();
    expect(useAlbum.getState().sections).toEqual(['plant', 'dishes']);
    presetAlbumSections();
    useAlbum.setState({ busy: true });
    presetAlbumSections('furniture');
    expect(useAlbum.getState().sections).toEqual(['plant', 'dishes']);
    useAlbum.setState({ busy: false });
  });

  it('merges changed tabs only when another tab is skipped', async () => {
    const fish = creatures.find((item) => item.kind === 'fish')!;
    const shore = creatures.find((item) => item.kind === 'shore')!;
    storage.setItem('arrowpetit-creature-owned-v1', JSON.stringify([fish.id]));
    useAlbum.setState({ sections: ['creature'], skipUnchanged: true, creatureTabs: ['fish', 'star'] });
    mocks.waitForTaskResult.mockResolvedValueOnce('succeeded');
    mocks.apiGet.mockResolvedValue({ status: 'succeeded', lines: [], skipped: { fish: 1 },
      results: { star: { count: 1, names: [shore.names['zh-CN']] } } });
    await startAlbum();
    expect(useAlbum.getState().lastPlan?.completedTabs).toEqual(['star']);
    expect(JSON.parse(storage.getItem('arrowpetit-creature-owned-v1')!)).toEqual([fish.id, shore.id]);
  });

  it('reviews only scanned tabs and discards stale choices when the next scan skips all tabs', async () => {
    const key = 'arrowpetit-creature-owned-v1';
    const fish = creatures.find((item) => item.kind === 'fish')!;
    storage.setItem(key, JSON.stringify([fish.id]));
    useAlbum.setState({ sections: ['creature'], creatureTabs: ['fish', 'star'], skipUnchanged: true });
    mocks.waitForTaskResult.mockResolvedValueOnce('succeeded').mockResolvedValueOnce('succeeded');
    mocks.apiGet.mockResolvedValue({ status: 'succeeded', lines: [], skipped: { fish: 1 },
      results: { star: { count: 2, names: ['n海胆', '绿海胆'] } } });
    await startAlbum();
    const review = useAlbum.getState().review!;
    expect(review.rows).toMatchObject([{ tab: 'star', candidates: ['海胆'] }]);
    await applyAlbumChoices(review, new Map([[0, '海胆']]), true);
    expect(readCreatureCounts()).toMatchObject({ fish: { owned: 1 }, star: { owned: 2 } });
    expect(correctionCount()).toBe(1);
    await retryAlbum();
    expect(useAlbum.getState().lastPlan?.totalUnmatched).toBe(0);
    expect(useAlbum.getState().lastPlan?.totalAdded).toBe(0);

    clearCorrections();
    await retryAlbum();
    const stale = useAlbum.getState().review!;
    expect(stale.rows).toHaveLength(1);
    const before = storage.getItem(key);
    mocks.apiGet.mockResolvedValue({ status: 'succeeded', lines: [], results: {}, skipped: { fish: 1, star: 2 } });
    await startAlbum();
    expect(useAlbum.getState().review).toBeNull();
    expect(useAlbum.getState().lastPlan).toBeNull();
    await applyAlbumChoices(stale, new Map([[0, '海胆']]), true);
    expect(correctionCount()).toBe(0);
    expect(storage.getItem(key)).toBe(before);
  });

  it('propagates beginManual runId, syncs display profile, and collects run cleanly on success (including Web UI)', async () => {
    mocks.waitForTaskResult.mockResolvedValueOnce('succeeded');
    mocks.apiGet.mockResolvedValue({
      status: 'succeeded',
      lines: ['扫描完成'],
      ...MINE,
      results: { dishes: { count: 1, names: [sampleDishes[0].name] } },
    });

    await startAlbum();

    expect(mocks.maaService.beginManual).toHaveBeenCalledWith('arrowpetit-album-sync');
    expect(mocks.maaService.connectController).toHaveBeenCalledWith(
      'arrowpetit-album-sync',
      { type: 'Win32' },
      'run-album-42',
    );
    expect(mocks.syncDisplayProfile).toHaveBeenCalledWith('arrowpetit-album-sync');
    expect(mocks.maaService.loadResource).toHaveBeenCalledWith(
      'arrowpetit-album-sync',
      ['resource'],
      'run-album-42',
    );
    expect(mocks.maaService.startTasks).toHaveBeenCalledWith(
      'arrowpetit-album-sync',
      expect.any(Array),
      expect.any(Array),
      '',
      false,
      {},
      { name: 'Win32', type: 'Win32' },
      undefined,
      'run-album-42',
    );
    expect(mocks.appState.registerTaskIdName).toHaveBeenCalledWith(301, expect.any(String));
    expect(mocks.stopInstanceTasks).toHaveBeenCalledWith(
      'arrowpetit-album-sync',
      'run-album-42',
      'collect',
    );
    expect(mocks.maaService.destroyInstance).toHaveBeenCalledWith('arrowpetit-album-sync');
    expect(mocks.toastError).not.toHaveBeenCalled();
    expect(JSON.parse(storage.getItem('arrowpetit-cuisine-owned-v1')!)).toEqual([sampleDishes[0].id]);
  });

  it('saves every tab as far as it was read, and asks only about those read whole', async () => {
    const key = 'arrowpetit-creature-owned-v1';
    storage.setItem(key, '["41024"]');
    storage.setItem('arrowpetit-cuisine-owned-v1', JSON.stringify([sampleDishes[0].id]));
    const results = {
      fish: page('银鯧', '赤紅'), // the second one is a guess
      star: { ...page('普通黃道蟹'), count: 2 },
      flower: page('錯雏菊'),
      dishes: page('海鮮大铺面'),
    };
    mocks.waitForTaskResult.mockResolvedValueOnce('succeeded');
    mocks.apiGet.mockResolvedValue({ status: 'succeeded', lines: ['扫描完成'], ...MINE, results });
    await startAlbum();
    expect(JSON.parse(storage.getItem(key)!)).toHaveLength(4);
    expect(JSON.parse(storage.getItem('arrowpetit-cuisine-owned-v1')!)).toEqual([sampleDishes[0].id, '海鲜大铺面']);
    const { lines, lastPlan, pendingStale } = useAlbum.getState();
    expect(lastPlan?.totalUnmatched).toBe(1);
    expect(pendingStale?.stale).toMatchObject([{ group: 'cuisine', ids: [sampleDishes[0].id] }]);
    expect(lines[0]).toBe('扫描完成');
    expect(lines[lines.length - 1]).toContain('有 1 种在游戏里没有收集');
  });

  it('rechecks choices in stages, keeps the cache unchanged and asks before unmarking', async () => {
    const key = 'arrowpetit-flower-owned-v1';
    storage.setItem(key, '["daisy:white"]');
    const results = { star: page('n海胆'), flower: page('錯雏菊') };
    mocks.waitForTaskResult.mockResolvedValueOnce('succeeded');
    mocks.apiGet.mockResolvedValue({ status: 'succeeded', lines: [], ...MINE, results });
    await startAlbum();
    const first = useAlbum.getState().review!;
    expect(first.rows[0].candidates).toContain('海胆');
    expect(first.rows[1].candidates).toContain('黄雏菊');
    await applyAlbumChoices(first, new Map([[0, '黄雏菊']]));
    expect(useAlbum.getState().review).toBe(first);
    await applyAlbumChoices(first, new Map([[0, '海胆']]));
    expect(JSON.parse(storage.getItem('arrowpetit-creature-owned-v1')!)).toHaveLength(1);
    const second = useAlbum.getState().review!;
    expect(second.rows.map((row) => row.raw)).toEqual(['錯雏菊']);
    await applyAlbumChoices(second, new Map([[0, '黄雏菊']]));
    expect(JSON.parse(storage.getItem(key)!)).toEqual(['daisy:white', 'daisy:yellow']);
    expect(useAlbum.getState().review).toBeNull();
    await confirmStale();
    expect(JSON.parse(storage.getItem(key)!)).toEqual(['daisy:yellow']);
    expect(results.star.names).toEqual(['n海胆']);
    expect(results.flower.names).toEqual(['錯雏菊']);
  });

  it('only adds selected names, rejecting duplicate or stale choices and unrelated guesses', async () => {
    const key = 'arrowpetit-flower-owned-v1';
    storage.setItem(key, '[]');
    storage.setItem('arrowpetit-album-session-v1', 'b'.repeat(32));
    const results = { flower: { count: 4, names: ['白雏菊', '錯雏菊', '某雏菊', '无相关候选XYZ'] } };
    mocks.apiGet.mockResolvedValue({ status: 'succeeded', lines: [], results });
    await retryAlbum();
    const first = useAlbum.getState().review!;
    expect(first.rows).toHaveLength(2);
    expect(first.rows[0].candidates).not.toContain('白雏菊');
    expect(first.rows[0].candidates.length).toBeLessThanOrEqual(6);
    await applyAlbumChoices(first, new Map([[0, '黄雏菊'], [1, '黄雏菊']]));
    expect(JSON.parse(storage.getItem(key)!)).toEqual(['daisy:white']);
    await applyAlbumChoices(first, new Map([[1, '黄雏菊']]));
    expect(JSON.parse(storage.getItem(key)!)).toEqual(['daisy:white', 'daisy:yellow']);
    expect(useAlbum.getState().lastPlan?.totalUnmatched).toBe(2);
    mocks.apiGet.mockResolvedValue(null);
    await retryAlbum();
    expect(useAlbum.getState().review).toBeNull();
    await applyAlbumChoices(first, new Map([[0, '红雏菊']]));
    expect(JSON.parse(storage.getItem(key)!)).toEqual(['daisy:white', 'daisy:yellow']);
  });

  it.each([
    ['vi-VN', 'Mở trang chính Bộ Sưu Tập trong game và giữ nhóm mặc định.'],
    ['en-US', 'Open the Omnidex home page in the game and keep the default grouping.'],
  ] as const)('localizes the Omnidex home-page failure in %s and keeps other log lines', async (language, message) => {
    setLanguage(language);
    const original = ['扫描中断', '请在游戏中打开万象收藏首页，保持默认分组。'];
    mocks.waitForTaskResult.mockResolvedValueOnce('failed');
    mocks.apiGet.mockResolvedValue({ status: 'failed', lines: original, results: null });
    await startAlbum();
    expect(useAlbum.getState().lines).toEqual(['扫描中断', message]);
    expect(mocks.toastError).toHaveBeenCalledWith(message);
    expect(original[1]).toBe('请在游戏中打开万象收藏首页，保持默认分组。');
  });

  it('offers cached names on task failure but only adds the choices, never replacing progress', async () => {
    const key = 'arrowpetit-flower-owned-v1';
    storage.setItem(key, '["daisy:white"]');
    mocks.waitForTaskResult.mockResolvedValueOnce('failed');
    mocks.apiGet.mockResolvedValue({ status: 'failed', lines: ['扫描中断'], results: {
      flower: { count: 2, names: ['青雏菊', '錯雏菊'] },
    } });
    await startAlbum();
    expect(useAlbum.getState().review?.rows[0].raw).toBe('錯雏菊');
    expect(storage.getItem(key)).toBe('["daisy:white"]');
    await applyAlbumChoices(useAlbum.getState().review!, new Map([[0, '黄雏菊']]), true);
    expect(correctionCount()).toBe(0);
    expect(JSON.parse(storage.getItem(key)!)).toEqual(['daisy:white', 'daisy:yellow']);
    expect(useAlbum.getState().pendingStale).toBeNull();
    expect(useAlbum.getState().review).toBeNull();
  });

  it('does not take names picked after a failed scan for the whole of the two creature tabs', async () => {
    const fromBag = 'arrowpetit-creature-from-bag-v1'; // see `markCollected`
    storage.setItem(fromBag, '1');
    mocks.waitForTaskResult.mockResolvedValueOnce('failed');
    mocks.apiGet.mockResolvedValue({ status: 'failed', lines: ['扫描中断'], results: {
      fish: { count: 9, names: ['银错'] }, star: { count: 9, names: ['n海胆'] },
    } });
    await startAlbum();
    const review = useAlbum.getState().review!;
    expect(review.rows.map(({ tab }) => tab)).toEqual(['fish', 'star']);
    await applyAlbumChoices(review, new Map([[0, '银鲳'], [1, '海胆']]));
    expect(JSON.parse(storage.getItem('arrowpetit-creature-owned-v1')!)).toHaveLength(2);
    expect(storage.getItem(fromBag)).toBe('1');
  });

  it('remembers only opted-in successful choices', async () => {
    const key = 'arrowpetit-flower-owned-v1';
    storage.setItem(key, '[]');
    storage.setItem('arrowpetit-album-session-v1', 'a'.repeat(32));
    const results = { flower: { count: 1, names: ['錯雏菊'] } };
    mocks.apiGet.mockResolvedValue({ status: 'succeeded', lines: [], results });
    await retryAlbum();
    await applyAlbumChoices(useAlbum.getState().review!, new Map([[0, '黄雏菊']]));
    expect(correctionCount()).toBe(0);
    await retryAlbum();
    await applyAlbumChoices(useAlbum.getState().review!, new Map([[0, '黄雏菊']]), true);
    expect(correctionCount()).toBe(1);
    storage.setItem(key, '[]');
    await retryAlbum();
    expect(useAlbum.getState().review).toBeNull();
    expect(storage.getItem(key)).toBe('["daisy:yellow"]');
    expect(useAlbum.getState().lines.join(' ')).toContain('已应用 1 条');
    expect(results.flower.names).toEqual(['錯雏菊']);
    clearCorrections();
    await retryAlbum();
    expect(useAlbum.getState().review?.rows).toHaveLength(1);
    expect(storage.getItem(key)).toBe('["daisy:yellow"]');
  });

  it('does not learn a selection when saving progress fails', async () => {
    storage.setItem('arrowpetit-flower-owned-v1', '[]');
    storage.setItem('arrowpetit-album-session-v1', 'a'.repeat(32));
    const results = { flower: { count: 1, names: ['錯雏菊'] } };
    mocks.apiGet.mockResolvedValue({ status: 'succeeded', lines: [], results });
    await retryAlbum();
    const review = useAlbum.getState().review!;
    vi.spyOn(storage, 'setItem').mockImplementationOnce(() => { throw new Error('quota'); });
    await applyAlbumChoices(review, new Map([[0, '黄雏菊']]), true);
    expect(useAlbum.getState().review).toBe(review);
    expect(correctionCount()).toBe(0);
    expect(storage.getItem('arrowpetit-flower-owned-v1')).toBe('[]');
  });

  it('ignores malformed, stale, wrong-tab, ambiguous and colliding memories', () => {
    const key = 'arrowpetit-album-corrections-v1';
    const row = { tab: 'flower' as const, raw: '錯雏菊', index: 0, candidates: ['黄雏菊'] };
    const item = { tab: row.tab, raw: row.raw, label: '黄雏菊' };
    const results = { flower: { count: 2, names: [row.raw, '某雏菊'] } };
    for (const bad of ['{', '[null]', '{}', JSON.stringify([{ ...item, tab: 'fish' }]),
      JSON.stringify([{ ...item, label: '无效名称' }]), JSON.stringify([item, item])]) {
      storage.setItem(key, bad);
      expect(recallChoices(results, [row])).toEqual([]);
    }
    storage.setItem(key, JSON.stringify([item, { ...item, raw: '某雏菊' }]));
    expect(recallChoices(results, [row, { ...row, raw: '某雏菊', index: 1 }])).toEqual([]);
    expect(recallChoices({ flower: { count: 2, names: [row.raw, row.raw] } }, [row])).toEqual([]);
  });

  it('sends stop action with observed runId when user aborts via stopAlbum()', async () => {
    mocks.waitForTaskResult.mockImplementationOnce(
      (_id: number, options?: { signal?: AbortSignal }) =>
        new Promise((_resolve, reject) => {
          options?.signal?.addEventListener('abort', () => {
            const err = new Error('aborted');
            err.name = 'AbortError';
            reject(err);
          });
        }),
    );
    mocks.apiGet.mockResolvedValue(null);

    const pending = startAlbum();
    await vi.waitFor(() => {
      expect(mocks.maaService.startTasks).toHaveBeenCalledTimes(1);
    });
    stopAlbum();
    await pending;

    expect(mocks.stopInstanceTasks).toHaveBeenCalledWith(
      'arrowpetit-album-sync',
      'run-album-42',
      'stop',
    );
    expect(mocks.maaService.destroyInstance).toHaveBeenCalledWith('arrowpetit-album-sync');
    expect(mocks.toastError).not.toHaveBeenCalled();
    expect(useAlbum.getState().busy).toBe(false);
    expect(useAlbum.getState().stopping).toBe(false);
  });

  it('shows a warning toast when marks are to be confirmed, so users with the dialog closed are told', async () => {
    storage.setItem(DISHES, JSON.stringify(sampleDishes.map(({ id }) => id)));
    const plan = planAlbumSync({ dishes: page(sampleDishes[0].name) }, askableMarks(await takeMarks(), MINE.account));
    await applyAlbumPlan(plan, { lines: ['扫描完成'], results: null, ...MINE });
    expect(useAlbum.getState().pendingStale?.stale).toEqual(plan.stale);
    await vi.waitFor(() => expect(mocks.toastWarning).toHaveBeenCalledTimes(1));
    expect(mocks.toastSuccess).not.toHaveBeenCalled();
  });

  it('re-reads store state after syncDisplayProfile and keeps preparation alive', async () => {
    const stopKeepAlive = vi.fn();
    mocks.maaService.keepPreparationAlive.mockReturnValueOnce(stopKeepAlive);
    mocks.syncDisplayProfile.mockImplementationOnce(async () => {
      mocks.appState.globalOptionValues = { DisplayProfile: { caseName: 'Fullscreen16x10' } };
      mocks.appState.maaVersion = '5.4.0';
      return 'Fullscreen16x10';
    });
    mocks.waitForTaskResult.mockResolvedValueOnce('succeeded');
    mocks.apiGet.mockResolvedValue({
      status: 'succeeded',
      lines: ['扫描完成'],
      results: { dishes: { count: 1, names: [sampleDishes[0].name] } },
    });

    await startAlbum();

    expect(mocks.maaService.keepPreparationAlive).toHaveBeenCalledWith(
      'arrowpetit-album-sync',
      'run-album-42',
    );
    expect(stopKeepAlive).toHaveBeenCalled();
    expect(mocks.generateTaskPipelineOverride).toHaveBeenCalledWith(
      expect.any(Object),
      expect.any(Object),
      'Win32',
      'Base',
      { DisplayProfile: { caseName: 'Fullscreen16x10' } },
    );
    expect(mocks.buildPiEnvVars).toHaveBeenCalledWith(
      expect.objectContaining({ maaVersion: '5.4.0' }),
    );
  });

  it('skips destroyInstance and focusWindow when stopInstanceTasks reports still running', async () => {
    mocks.isTauri.mockReturnValue(true);
    mocks.stopInstanceTasks.mockResolvedValueOnce(false);
    mocks.waitForTaskResult.mockResolvedValueOnce('failed');
    mocks.invoke.mockResolvedValue(null);

    await startAlbum();

    expect(mocks.maaService.destroyInstance).not.toHaveBeenCalled();
    expect(mocks.focusWindow).not.toHaveBeenCalled();
    expect(mocks.toastError).toHaveBeenCalled();
  });

  it('skips destroyInstance and focusWindow when stopInstanceTasks rejects', async () => {
    mocks.isTauri.mockReturnValue(true);
    mocks.stopInstanceTasks.mockRejectedValueOnce(new Error('IPC stop failed'));
    mocks.waitForTaskResult.mockResolvedValueOnce('failed');
    mocks.invoke.mockResolvedValue(null);

    await startAlbum();

    expect(mocks.maaService.destroyInstance).not.toHaveBeenCalled();
    expect(mocks.focusWindow).not.toHaveBeenCalled();
    expect(mocks.toastError).toHaveBeenCalledWith('IPC stop failed');
  });

  it('aborts active album sync on global mxu-stop-tasks event', async () => {
    const doc = new EventTarget();
    vi.stubGlobal('document', doc);
    mocks.waitForTaskResult.mockImplementationOnce(
      (_id: number, options?: { signal?: AbortSignal }) =>
        new Promise((_resolve, reject) => {
          options?.signal?.addEventListener('abort', () => reject(new Error('aborted')));
        }),
    );

    const pending = startAlbum();
    await vi.waitFor(() => {
      expect(mocks.maaService.startTasks).toHaveBeenCalledTimes(1);
    });
    doc.dispatchEvent(new Event('mxu-stop-tasks'));
    await pending;

    expect(mocks.stopInstanceTasks).toHaveBeenCalledWith(
      'arrowpetit-album-sync',
      'run-album-42',
      'stop',
    );
    expect(useAlbum.getState().busy).toBe(false);
  });

  it('fires warning toast instead of green success when a scan matches zero of non-zero expected', async () => {
    const plan = planAlbumSync({ dishes: { count: 3, names: ['   ', '   ', '   '] } });
    await applyAlbumPlan(plan, { lines: ['扫描完成'], results: null, ...MINE });
    await vi.waitFor(() => {
      expect(mocks.toastWarning).toHaveBeenCalledTimes(1);
    });
    expect(mocks.toastSuccess).not.toHaveBeenCalled();
  });

  it('prunes the added candidates from the review of a failed scan and makes no summary of it', async () => {
    storage.setItem('arrowpetit-flower-owned-v1', '[]');
    mocks.waitForTaskResult.mockResolvedValueOnce('failed');
    mocks.apiGet.mockResolvedValue({
      status: 'failed',
      lines: ['水生 · 已缓存识别结果', '页面已切换，停止输入。'],
      results: { flower: { count: 2, names: ['錯雏菊', '某雏菊'] } },
    });
    await startAlbum();
    expect(useAlbum.getState().lines).toContain('页面已切换，停止输入。');
    const review = useAlbum.getState().review!;
    expect(review.rows).toHaveLength(2);
    expect(review.rows[1].candidates).toContain('黄雏菊');

    await applyAlbumChoices(review, new Map([[0, '黄雏菊']]));
    expect(useAlbum.getState().lastPlan).toBeNull();
    const remaining = useAlbum.getState().review!;
    expect(remaining.rows).toHaveLength(1);
    expect(remaining.rows[0].candidates).not.toContain('黄雏菊');
  });

  it('prevents staged apply from remembering originally duplicate raw strings and blocks alias duplicates', async () => {
    storage.setItem('arrowpetit-flower-owned-v1', '[]');
    storage.setItem('arrowpetit-album-session-v1', 'd'.repeat(32));
    // Same raw OCR string appears twice -> ambiguous, must never be remembered even across stages.
    const dupResults = { flower: { count: 2, names: ['錯雏菊', '錯雏菊'] } };
    mocks.apiGet.mockResolvedValue({ status: 'succeeded', lines: [], results: dupResults });
    await retryAlbum();
    const stage1 = useAlbum.getState().review!;
    expect(stage1.rows).toHaveLength(2);
    await applyAlbumChoices(stage1, new Map([[0, '黄雏菊']]), true);
    expect(correctionCount()).toBe(0);
    const stage2 = useAlbum.getState().review!;
    expect(stage2.rows).toHaveLength(1);
    await applyAlbumChoices(stage2, new Map([[0, '白雏菊']]), true);
    expect(correctionCount()).toBe(0);

    // Rejects picking two different labels that resolve to the same canonical flower ID.
    const aliasReview = {
      report: {
        status: 'succeeded' as const,
        lines: [],
        results: { flower: { count: 2, names: ['白大花马齿x', '白马齿x'] } },
      },
      rows: [
        { tab: 'flower' as const, index: 0, raw: '白大花马齿x', candidates: ['白大花马齿苋'] },
        { tab: 'flower' as const, index: 1, raw: '白马齿x', candidates: ['白马齿苋'] },
      ],
    };
    useAlbum.setState({ review: aliasReview });
    storage.setItem('arrowpetit-flower-owned-v1', '[]');
    await applyAlbumChoices(aliasReview, new Map([[0, '白大花马齿苋'], [1, '白马齿苋']]));
    // Rejected as canonical duplicate -> review stays untouched and nothing written.
    expect(useAlbum.getState().review).toBe(aliasReview);
    expect(storage.getItem('arrowpetit-flower-owned-v1')).toBe('[]');
  });
});

/**
 * 料理记录按账号保存：工作台可以切到别的账号查看，「同步万象收藏」要写进扫描的那个账号，报告没说时是游戏
 * 当前账号。这个假的菜品存储记下每次读写落在哪个账号上，写盘可以设成失败。
 */
function accountDishStorage(game: string, dishes: Record<string, string[]>) {
  const state = { viewing: game, failWrite: null as Error | null, prepared: 0 };
  const writes: { account: string; dishes: string[] }[] = [];
  const storage: DishProgressStorage = {
    marks: async () => new Map(Object.entries(dishes).map(([account, ids]) => [account, JSON.stringify(ids)])),
    prepare: async (account) => {
      state.prepared++;
      state.viewing = account ?? game;
      return state.viewing;
    },
    getItem: () => JSON.stringify([...(dishes[state.viewing] ?? [])].sort()),
    setItem: async (_key, value) => {
      await Promise.resolve();
      if (state.failWrite) throw state.failWrite;
      dishes[state.viewing] = JSON.parse(value);
      writes.push({ account: state.viewing, dishes: JSON.parse(value) });
    },
  };
  return { state, writes, storage };
}

describe('albumService writes into the scanned account', () => {
  let storage: MemoryStorage;

  beforeEach(() => {
    setLanguage('zh-CN');
    vi.clearAllMocks();
    storage = new MemoryStorage();
    vi.stubGlobal('localStorage', storage);
    vi.stubGlobal('window', { setInterval: vi.fn(() => 1), clearInterval: vi.fn(), dispatchEvent: vi.fn() });
    ingredientSync.calls.length = 0;
    useAlbum.setState({
      busy: false,
      retrying: false,
      stopping: false,
      sections: ['dishes', 'plant'],
      lines: [],
      lastPlan: null,
      pendingAccount: null,
      pendingStale: null,
      review: null,
      saving: false,
    });
  });

  afterEach(() => {
    setLanguage('en-US');
    vi.unstubAllGlobals();
  });

  const [dishA, dishB] = sampleDishes;

  it('aligns before unmarking, so dishes and ingredients go to the same account', async () => {
    const { state, writes, storage: dishStorage } = accountDishStorage('CN:100001', {
      'CN:100001': [dishA.id, dishB.id],
      'CN:100002': [dishB.id],
    });
    setDishProgressStorage(dishStorage);
    const results = { dishes: page(dishA.name) };
    mocks.waitForTaskResult.mockResolvedValueOnce('succeeded');
    mocks.apiGet.mockResolvedValue({ status: 'succeeded', lines: [], ...MINE, results });
    await startAlbum();
    expect(useAlbum.getState().pendingStale).toMatchObject({ account: 'CN:100001', stale: [{ ids: [dishB.id] }] });
    ingredientSync.calls.length = state.prepared = 0;

    state.viewing = 'CN:100002'; // 确认框显示期间，在料理工作台切到了另一个账号
    const first = confirmStale();
    const second = confirmStale(); // 连点两次只写一次
    expect(useAlbum.getState().saving).toBe(true);
    await Promise.all([first, second]);

    expect(state.prepared).toBe(1);
    expect(writes).toEqual([{ account: 'CN:100001', dishes: [dishA.id] }]);
    expect(ingredientSync.calls).toEqual(['CN:100001']);
    expect(useAlbum.getState()).toMatchObject({ pendingStale: null, saving: false });
    await vi.waitFor(() => expect(mocks.toastSuccess).toHaveBeenCalledOnce());
  });

  it('unmarks in the scanned account though the game is on another one by then', async () => {
    const dishes = { 'CN:100001': [dishB.id], 'CN:100002': [dishA.id, dishB.id] };
    const { writes, storage: dishStorage } = accountDishStorage('CN:100001', dishes);
    setDishProgressStorage(dishStorage);
    const stale = [{ group: 'cuisine' as const, ids: [dishB.id], names: [dishB.name] }];
    useAlbum.setState({ pendingStale: { stale, account: 'CN:100002' } });
    await confirmStale();
    expect(writes).toEqual([{ account: 'CN:100002', dishes: [dishA.id] }]);
    expect(dishes['CN:100001']).toEqual([dishB.id]);
    expect(ingredientSync.calls).toEqual(['CN:100002']);
    expect(useAlbum.getState().pendingStale).toBeNull();
  });

  it('aligns before saving choices from the review list', async () => {
    const { state, writes, storage: dishStorage } = accountDishStorage('CN:100001', { 'CN:100001': [], 'CN:100002': [] });
    setDishProgressStorage(dishStorage);
    const typo = `${dishA.name.slice(0, -1)}☆`;
    const results = { dishes: { count: 1, names: [typo] } };
    const review = {
      report: { status: 'succeeded' as const, lines: [], ...MINE, results },
      rows: [{ tab: 'dishes' as const, index: 0, raw: typo, candidates: [dishA.name] }],
    };
    useAlbum.setState({ review });
    state.viewing = 'CN:100002';
    await applyAlbumChoices(review, new Map([[0, dishA.name]]));
    expect(state.prepared).toBe(1);
    expect(writes).toEqual([{ account: 'CN:100001', dishes: [dishA.id] }]);
    expect(ingredientSync.calls).toEqual(['CN:100001']);
  });

  it('reports a failed record write instead of success and keeps the other groups unchanged', async () => {
    const { state, writes, storage: dishStorage } = accountDishStorage('CN:100001', { 'CN:100001': [dishA.id, dishB.id] });
    setDishProgressStorage(dishStorage);
    storage.setItem('arrowpetit-crop-owned-v1', '[30215]');
    const marks = askableMarks(await takeMarks(), 'CN:100001');
    const plan = planAlbumSync({ dishes: page(dishA.name), crop: page() }, marks);
    expect(plan.stale.map(({ group }) => group)).toEqual(['crop', 'cuisine']);
    useAlbum.setState({ pendingStale: { stale: plan.stale, account: 'CN:100001' } });

    state.failWrite = new Error('record write failed');
    await confirmStale();
    expect(writes).toEqual([]);
    expect(storage.getItem('arrowpetit-crop-owned-v1')).toBe('[30215]');
    expect(ingredientSync.calls).toEqual([]);
    expect(mocks.toastSuccess).not.toHaveBeenCalled();
    await vi.waitFor(() => expect(mocks.toastError).toHaveBeenCalledWith('record write failed'));
    const { lines } = useAlbum.getState();
    expect(lines[lines.length - 1]).toBe('record write failed');
  });
});

