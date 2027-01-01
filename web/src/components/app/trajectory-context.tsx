import { createContext, useCallback, useContext, useMemo, type ReactNode } from "react";
import { useSearchParams } from "react-router-dom";

type Ctx = { trialId: string | null; open: (id: string) => void; close: () => void };
const TrajectoryContext = createContext<Ctx | null>(null);

/** The inspected trial lives in the URL (?trial=<id>) so trajectories are linkable. */
export function TrajectoryProvider({ children }: { children: ReactNode }) {
  const [params, setParams] = useSearchParams();
  const trialId = params.get("trial");
  const open = useCallback(
    (id: string) =>
      setParams((p) => {
        const n = new URLSearchParams(p);
        n.set("trial", id);
        return n;
      }),
    [setParams],
  );
  const close = useCallback(
    () =>
      setParams((p) => {
        const n = new URLSearchParams(p);
        n.delete("trial");
        return n;
      }),
    [setParams],
  );
  const value = useMemo(() => ({ trialId, open, close }), [trialId, open, close]);
  return <TrajectoryContext.Provider value={value}>{children}</TrajectoryContext.Provider>;
}

export function useTrajectory() {
  const ctx = useContext(TrajectoryContext);
  if (!ctx) throw new Error("useTrajectory must be used inside TrajectoryProvider");
  return ctx;
}
