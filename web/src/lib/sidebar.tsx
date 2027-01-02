import { createContext, useCallback, useContext, useState, type ReactNode } from "react";

/** Whether the user tucked the main navigation away (only focus pages like Sessions honour it). */
type Ctx = { collapsed: boolean; toggle: () => void };
const SidebarContext = createContext<Ctx>({ collapsed: false, toggle: () => {} });
const KEY = "maxwell:sidebar";

export function SidebarProvider({ children }: { children: ReactNode }) {
  const [collapsed, setCollapsed] = useState(() => localStorage.getItem(KEY) === "collapsed");
  const toggle = useCallback(() => {
    setCollapsed((c) => {
      localStorage.setItem(KEY, c ? "open" : "collapsed");
      return !c;
    });
  }, []);
  return <SidebarContext.Provider value={{ collapsed, toggle }}>{children}</SidebarContext.Provider>;
}

export const useMainSidebar = () => useContext(SidebarContext);
