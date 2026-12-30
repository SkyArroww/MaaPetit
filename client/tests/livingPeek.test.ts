import * as React from 'react';
import type { Root } from 'react-dom/client';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { setLanguage } from '@/i18n';
import { loadLivingEntries, type LivingEntry } from '@/utils/livingLookup';
import { makeWorkbenchDom, type WorkbenchElement } from './stubs/workbenchDom';

vi.mock('@/components/handbook/HandbookItemIcon', () => ({ HandbookItemIcon: () => null }));

import { NeighborWorkbenchModal } from '@/components/NeighborWorkbenchModal';
import { LivingPeekCard } from '@/components/living/LivingPeekCard';

const OWNED = 'arrowpetit-furniture-owned-v1';
let dom: ReturnType<typeof makeWorkbenchDom>;
let root: Root;
let store: Map<string, string>;
let entry: (name: string) => LivingEntry;

beforeEach(async () => {
  setLanguage('zh-CN');
  dom = makeWorkbenchDom();
  store = new Map();
  vi.stubGlobal('localStorage', {
    getItem: (key: string) => store.get(key) ?? null,
    setItem: (key: string, value: string) => { store.set(key, value); },
    removeItem: (key: string) => { store.delete(key); },
  });
  vi.stubGlobal('React', React);
  vi.stubGlobal('IS_REACT_ACT_ENVIRONMENT', true);
  vi.stubGlobal('document', dom.document);
  vi.stubGlobal('window', dom.document.defaultView);
  vi.stubGlobal('requestAnimationFrame', dom.scheduleFrame);
  vi.stubGlobal('cancelAnimationFrame', dom.cancelFrame);
  const entries = await loadLivingEntries();
  entry = (name) => entries.get(name)!;
  const { createRoot } = await import('react-dom/client');
  root = createRoot(dom.document.body.appendChild(dom.document.createElement('div')) as unknown as HTMLElement);
});
afterEach(async () => {
  await React.act(async () => root.unmount());
  vi.unstubAllGlobals();
});

const render = (node: React.ReactNode) => React.act(async () => root.render(node));
const elements = () => dom.document.body.elements() as WorkbenchElement[];
const button = (text: string) =>
  elements().find((element) => element.tagName.toLowerCase() === 'button' && element.textContent.includes(text));
const click = (element: WorkbenchElement) => React.act(async () => element.click());
const peek = () => elements().find((element) => element.getAttribute('data-living-peek') !== null);

describe('the furniture and clothing card on the friends page', () => {
  it('finds every named gift and outfit in one of the two handbooks', () => {
    expect(entry('桃林侠风木人桩').catalog.id).toBe('furniture');
    expect(entry('红穗侠风挚友服').catalog.id).toBe('clothing');
  });

  it('says how to get the item and who sells it', async () => {
    const onSearchAggregator = vi.fn();
    await render(React.createElement(LivingPeekCard, { entry: entry('布艺小方凳'), onClose: vi.fn(), onSearchAggregator }));
    expect(peek()!.textContent).toContain('220 碎钱');
    await click(button('聚合站')!);
    expect(onSearchAggregator).toHaveBeenCalledWith('布艺小方凳');
  });

  it('marks the item in the same place as the furniture page', async () => {
    const { item } = entry('布艺小方凳');
    store.set(OWNED, JSON.stringify(['1101']));
    await render(React.createElement(LivingPeekCard, { entry: entry('布艺小方凳'), onClose: vi.fn() }));
    expect(peek()!.textContent).toContain('未收集');
    await click(elements().find((element) => element.getAttribute('data-collect-icon') === 'no')!);
    expect(peek()!.textContent).toContain('已收集');
    expect(JSON.parse(store.get(OWNED)!)).toEqual(['1101', String(item.id)]);
  });

  it('tells players that gifts can be opened and lead to the market', async () => {
    await render(React.createElement(NeighborWorkbenchModal, { open: true, onClose: vi.fn(), initialNeighborId: 'manna' }));
    await React.act(async () => { await loadLivingEntries(); });
    const hint = (name: string) => elements().find((element) => element.getAttribute(name) !== null);
    expect(hint('data-gifts-hint')!.textContent).toContain('聚合站');
    expect(hint('data-gift-tag-hint')).toBeUndefined();
    await click(elements().find((element) => element.getAttribute('data-gift-tag') === '黑色')!);
    expect(hint('data-gift-tag-hint')!.textContent).toContain('聚合站');
  });

  it('drops a gift and its parent tag when another neighbor is opened from a page jump', async () => {
    const page = (initialNeighborId: string, jumpSeq: number) => React.createElement(NeighborWorkbenchModal, {
      open: true, variant: 'page', onClose: vi.fn(), initialNeighborId, jumpSeq,
    });
    await render(page('manna', 1));
    await click(elements().find((element) => element.getAttribute('data-gift-tag') === '黑色')!);
    await click(button('公园长凳')!);
    expect(peek()).toBeDefined();
    await render(page('harpeno', 2));
    expect(Boolean(peek())).toBe(false);
    expect(elements().some((element) => element.getAttribute('data-gift-tag-peek'))).toBe(false);
    await render(page('manna', 3));
    expect(Boolean(peek())).toBe(false);
  });

  it('opens from a named gift, an outfit and a tag list, and goes back to where it was', async () => {
    const onSearchAggregator = vi.fn();
    await render(React.createElement(NeighborWorkbenchModal, {
      open: true, onClose: vi.fn(), initialNeighborId: 'manna', onSearchAggregator,
    }));
    await React.act(async () => { await loadLivingEntries(); });
    for (const name of ['桃林侠风木人桩', '红穗侠风挚友服']) {
      await click(button(`${name}`)!);
      expect(peek()!.getAttribute('data-living-peek')).toBe(String(entry(name).item.id));
      await click(peek()!.elements('button').find((element) => element.getAttribute('aria-label') === '关闭')!);
      expect(peek()).toBeUndefined();
    }
    await click(elements().find((element) => element.getAttribute('data-gift-tag') === '黑色')!);
    expect(button('公园长凳')!.textContent).toContain('›');
    await click(button('公园长凳')!);
    expect(peek()).toBeDefined();
    await click(peek()!.elements('button').find((element) => element.getAttribute('aria-label') === '关闭')!);
    expect(peek()).toBeUndefined();
    expect(elements().some((element) => element.getAttribute('data-gift-tag-peek') === '黑色')).toBe(true);
  });
});
