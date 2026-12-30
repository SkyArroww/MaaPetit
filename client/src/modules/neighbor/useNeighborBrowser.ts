import { useEffect, useRef, useState } from 'react';
import { useHandbookProgress } from '@/hooks/useHandbookProgress';
import { handbookName } from '@/utils/handbook';
import { filterNeighbors, neighborById } from '@/utils/handbookNeighbors';

const neighborIds = new Set(neighborById.keys());

type ProgressFilter = Parameters<typeof filterNeighbors>[1];

export function useNeighborBrowser(
  open: boolean, isPage: boolean, language: string, initialNeighborId?: string | null, jumpSeq?: number,
) {
  const [id, setId] = useState(initialNeighborId);
  const [query, setQuery] = useState('');
  const [mode, setMode] = useState<ProgressFilter>('all');
  const { owned, saveFailed, toggle, mark } = useHandbookProgress(
    'arrowpetit-neighbor-met-v1',
    neighborIds,
    open,
    (neighborId) => {
      const neighbor = neighborById.get(neighborId);
      return neighbor ? handbookName(neighbor.names, language) : undefined;
    },
  );

  const lastAppliedJumpSeqRef = useRef<number>(0);
  const initializedModalRef = useRef(false);

  useEffect(() => {
    if (!open) return;
    if (isPage && jumpSeq !== undefined) {
      if (jumpSeq === 0 || jumpSeq === lastAppliedJumpSeqRef.current) return;
      lastAppliedJumpSeqRef.current = jumpSeq;
    } else if (!isPage) {
      if (initializedModalRef.current) return;
      initializedModalRef.current = true;
    }
    if (initialNeighborId !== undefined) {
      setId(initialNeighborId);
    }
  }, [open, isPage, jumpSeq, initialNeighborId]);

  const neighbor = id ? neighborById.get(id) : undefined;
  const visible = filterNeighbors(query, mode, owned);
  function toggleNeighbor(neighborId: string) {
    const item = neighborById.get(neighborId);
    if (item) toggle(neighborId, handbookName(item.names, language));
  }
  return { neighbor, select: setId, query, setQuery, mode, setMode, visible, owned, saveFailed, mark, toggleNeighbor };
}
