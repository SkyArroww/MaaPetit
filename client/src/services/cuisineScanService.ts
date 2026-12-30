/**
 * Start the agent's cooking scans from the workbench, without touching the user's task queue.
 *
 * The scan writes the account's cooking record itself (`config/cuisine/`); when it
 * finishes the workbench follows the game's current account again and reloads it, so the
 * new counts show even if another account was picked by hand.
 */
import { create } from 'zustand';
import i18n from '@/i18n';
import { useCuisineRecordStore } from '@/stores/cuisineRecordStore';
import { parseDishScan, type DishScan, type Policy } from '@/utils/dishPlan';
import { getConfigDir, joinPath, isTauri, isWindowsOS } from '@/utils/paths';

const INSTANCE_ID = 'arrowpetit-cuisine-scan';

// Load the toast library lazily so that importing the workbench stays cheap.
function notifyToast(kind: 'success' | 'error', message: string): void {
  void import('sonner').then(({ toast }) => {
    toast[kind](message);
  });
}

/**
 * Which workbench run is going: the inventory scan (free cooking list), the recipe scan
 * (烹饪台菜谱) or auto-cooking a workbench plan. Only one runs at a time.
 */
export type CuisineScanKind = 'inventory' | 'recipes' | 'autoCook' | 'foodScan' | 'foodSelect';

interface DishDraft {
  mode: Policy['mode'];
  values: Record<Policy['mode'], string>;
  buff: boolean;
  perfect: boolean;
  edits: ReadonlyMap<string, number>;
}

interface CuisineScanState {
  draft: DishDraft;
  editPlan: (patch: Partial<DishDraft>) => void;
  food: DishScan | null;
  active: AbortController | null;
  kind: CuisineScanKind | null;
  /** Stop was asked for and the agent is winding down: the stop button takes no more clicks. */
  stopping: boolean;
  message: string;
  /** The scan the message belongs to, so each button shows only its own result. */
  messageKind: CuisineScanKind | 'explore' | null;
}

export const useCuisineScan = create<CuisineScanState>((set) => ({
  draft: { mode: 'ratio', values: { ratio: '2', reserve: '5000' }, buff: false, perfect: false, edits: new Map() },
  editPlan: patch => set(state => {
    if (state.active) return state;
    return {
      draft: { ...state.draft, ...patch },
      // A previous preselection only describes the submitted plan.
      ...(state.messageKind === 'foodSelect' ? { messageKind: null, message: '' } : {}),
    };
  }),
  food: null,
  active: null,
  kind: null,
  stopping: false,
  message: '',
  messageKind: null,
}));

/** The scan drives the game window on this computer, so only the desktop client can start it. */
export function cuisineScanAvailable(): boolean {
  return isTauri();
}

// The serving picker uses the Win32 foreground wheel under the pointer.
export function dishScanAvailable(): boolean {
  return cuisineScanAvailable() && isWindowsOS();
}

export function stopCuisineScan(): void {
  const { active, stopping } = useCuisineScan.getState();
  if (!active || stopping) return;
  useCuisineScan.setState({ stopping: true });
  active.abort();
}

/** The scan wrote the game's current account: follow it again, then reload. */
async function showCurrentAccount(): Promise<void> {
  if (useCuisineRecordStore.getState().chosenKey !== null) useCuisineRecordStore.setState({ chosenKey: null });
  await useCuisineRecordStore.getState().load();
}

const SCANS: Record<CuisineScanKind, { taskName: string; entry: string; label: string; running: string; done: string }> = {
  foodScan: {
    taskName: 'glenn_food',
    entry: 'ArrowPetit_GlennFood',
    label: 'dishShop.scan',
    running: 'dishShop.scanning',
    done: 'dishShop.scanned',
  },
  foodSelect: {
    taskName: 'glenn_food',
    entry: 'ArrowPetit_GlennFood',
    label: 'dishShop.select',
    running: 'dishShop.selecting',
    done: 'dishShop.selected',
  },
  inventory: {
    taskName: 'cooking_inventory_scan_next',
    entry: 'ArrowPetit_CookingInventoryScanNext',
    label: 'cookingWorkbench.inventoryScan',
    running: 'cookingWorkbench.inventoryScanRunning',
    done: 'cookingWorkbench.inventoryScanDone',
  },
  recipes: {
    taskName: 'cooking_recipe_scan_next',
    entry: 'ArrowPetit_CookingRecipeScanNext',
    label: 'cookingWorkbench.syncStation',
    running: 'cookingWorkbench.syncStationRunning',
    done: 'cookingWorkbench.syncStationDone',
  },
  autoCook: {
    taskName: 'auto_cook',
    entry: 'ArrowPetit_AutoCook',
    label: 'cookingWorkbench.autoCookStart',
    running: 'cookingWorkbench.autoCookRunning',
    done: 'cookingWorkbench.autoCookDone',
  },
};

async function startScan(kind: CuisineScanKind, params: Record<string, unknown> = {}): Promise<void> {
  const shop = kind === 'foodScan' || kind === 'foodSelect';
  if (useCuisineScan.getState().active || !(shop ? dishScanAvailable() : cuisineScanAvailable())) return;
  const exploring = kind === 'autoCook' && params.explore === true;
  const scan = exploring ? {
    ...SCANS.autoCook,
    label: 'cookingWorkbench.exploreStart',
    running: 'cookingWorkbench.exploreRunning',
    done: 'cookingWorkbench.exploreDone',
  } : SCANS[kind];
  const active = new AbortController();
  let startedRecordTask = false;
  let reloaded = false;
  useCuisineScan.setState({ active, kind, stopping: false, message: i18n.t(scan.running), messageKind: exploring ? 'explore' : kind });
  document.addEventListener('mxu-stop-tasks', stopCuisineScan);
  try {
    if (shop) {
      const { CUISINE_RECIPES, getRecipeName } = await import('@/utils/cuisineRecipes');
      const { EN_RECIPE_NAMES } = await import('@/utils/cuisineRecipesEn');
      const { localizedPackName } = await import('@/utils/handbook');
      params.request = crypto.randomUUID();
      params.names = Object.fromEntries(CUISINE_RECIPES.map(recipe => [
        recipe.id, [EN_RECIPE_NAMES[recipe.name], localizedPackName(recipe.name, 'zh-TW'), getRecipeName(recipe)],
      ]));
    }
    if (kind === 'inventory') {
      // 扫描前把万象收藏的最新收集情况写进料理记录，扫描用它缩小识别候选
      const { syncCollectedIngredients } = await import('./cuisineCollectedSync');
      await syncCollectedIngredients();
      if (active.signal.aborted) {
        // 同步收藏期间点了停止：不再启动扫描
        useCuisineScan.setState({ message: '' });
        return;
      }
    }
    let completed = false;
    async function readProgress() {
      const { readTextFile } = await import('@tauri-apps/plugin-fs');
      const path = joinPath(await getConfigDir(), 'glenn-food-progress.json');
      const raw = await readTextFile(path).catch(() => '');
      if (!raw) return;
      const state = JSON.parse(raw);
      if (state?.request === params.request) return state;
    }
    // Progress is optional, including while the agent is replacing the file.
    const progress = () => readProgress().catch(() => undefined);
    const { runWorkbenchTask } = await import('./workbenchTask');
    startedRecordTask = !shop;
    await runWorkbenchTask({
      instanceId: INSTANCE_ID,
      taskName: scan.taskName,
      label: i18n.t(scan.label),
      entry: scan.entry,
      params,
      signal: active.signal,
      pollIntervalMs: 1000,
      poll: shop ? async () => {
        if (completed) return;
        const state = await progress();
        if (state?.slot && !completed && useCuisineScan.getState().active === active) {
          const counts = i18n.t('dishShop.progress', { slot: state.slot, checked: state.checked });
          useCuisineScan.setState({ message: i18n.t(scan.running) + ' ' + counts });
        }
      } : undefined,
      failureDetail: shop ? async () => (await progress())?.error ?? '' : undefined,
      onSuccess: async () => {
        completed = true;
        if (kind === 'foodScan') {
          const { readTextFile } = await import('@tauri-apps/plugin-fs');
          const raw = await readTextFile(joinPath(await getConfigDir(), 'glenn-food.json'));
          const food = parseDishScan(raw, String(params.scan));
          useCuisineScan.setState(state => ({ food, draft: { ...state.draft, edits: new Map() } }));
        } else if (kind !== 'foodSelect') {
          reloaded = true;
          await showCurrentAccount();
        }
        const message = i18n.t(scan.done);
        useCuisineScan.setState({ message });
        notifyToast('success', message);
      },
      onError: (message, aborted) => {
        completed = true;
        useCuisineScan.setState({ message: aborted ? (shop ? i18n.t('dishShop.stopped') : '') : message });
      },
    });
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    useCuisineScan.setState({ message });
    notifyToast('error', message);
  } finally {
    document.removeEventListener('mxu-stop-tasks', stopCuisineScan);
    useCuisineScan.setState({ active: null, kind: null, stopping: false });
    // 停止或出错时，智能体已经写进记录的（比如探索成功的菜）也要显示出来；看的账号不变
    if (startedRecordTask && !reloaded) await useCuisineRecordStore.getState().load().catch(() => undefined);
  }
}

/** 扫描库存：自由烹饪的食材列表 */
export function startInventoryScan(): Promise<void> {
  return startScan('inventory');
}

/** 同步烹饪台：读取菜谱列表四个分类里每道菜的解锁状态和熟练度 */
export function startRecipeScan(): Promise<void> {
  return startScan('recipes');
}

/** 按工作台「自动做菜」页签的方案做菜；参数整份交给智能体，不读自动流里的选项 */
export function startAutoCook(params: Record<string, unknown>): Promise<void> {
  return startScan('autoCook', params);
}

export function scanDishes(): Promise<void> {
  return startScan('foodScan', { scan: crypto.randomUUID() });
}

export function selectDishes(scan: string, sell: Record<number, number[]>, reserve: number): Promise<void> {
  return startScan('foodSelect', { scan, sell, reserve });
}
