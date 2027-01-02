import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { lazy, StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { createBrowserRouter, Outlet, RouterProvider, Navigate } from "react-router-dom";
import { Toaster } from "sonner";

import { AppShell } from "@/app-shell";
import { TrajectoryProvider } from "@/components/app/trajectory-context";
import { TooltipProvider } from "@/components/ui/tooltip";
import { I18nProvider } from "@/lib/i18n";

import "./index.css";

// Route-level code splitting: recharts only loads with the Overview page, etc.
const OverviewPage = lazy(() => import("@/pages/overview").then((m) => ({ default: m.OverviewPage })));
const TrialsPage = lazy(() => import("@/pages/trials").then((m) => ({ default: m.TrialsPage })));
const JobsPage = lazy(() => import("@/pages/jobs").then((m) => ({ default: m.JobsPage })));
const CheckpointsPage = lazy(() => import("@/pages/checkpoints").then((m) => ({ default: m.CheckpointsPage })));
const EvalsPage = lazy(() => import("@/pages/evals").then((m) => ({ default: m.EvalsPage })));
const TasksPage = lazy(() => import("@/pages/tasks").then((m) => ({ default: m.TasksPage })));
const DatasetsPage = lazy(() => import("@/pages/datasets").then((m) => ({ default: m.DatasetsPage })));
const SessionsPage = lazy(() => import("@/pages/sessions").then((m) => ({ default: m.SessionsPage })));

// Follow the OS appearance (grok2api's light/dark tokens are both defined in index.css).
const media = window.matchMedia("(prefers-color-scheme: dark)");
const applyTheme = () => document.documentElement.classList.toggle("dark", media.matches);
applyTheme();
media.addEventListener("change", applyTheme);

const queryClient = new QueryClient({ defaultOptions: { queries: { retry: 1, refetchOnWindowFocus: false } } });

const router = createBrowserRouter([
  {
    element: (
      <TrajectoryProvider>
        <Outlet />
      </TrajectoryProvider>
    ),
    children: [
      {
        element: <AppShell />,
        children: [
          // Sessions is the landing tab; Overview keeps its own URL.
          { path: "/", element: <Navigate to="/sessions" replace /> },
          { path: "/overview", element: <OverviewPage /> },
          { path: "/trials", element: <TrialsPage /> },
          { path: "/jobs", element: <JobsPage /> },
          { path: "/checkpoints", element: <CheckpointsPage /> },
          { path: "/evals", element: <EvalsPage /> },
          { path: "/tasks", element: <TasksPage /> },
          { path: "/datasets", element: <DatasetsPage /> },
          { path: "/sessions", element: <SessionsPage /> },
        ],
      },
    ],
  },
]);

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <I18nProvider>
      <QueryClientProvider client={queryClient}>
        <TooltipProvider delayDuration={250}>
          <RouterProvider router={router} />
          <Toaster position="bottom-right" theme="system" toastOptions={{ className: "text-xs" }} />
        </TooltipProvider>
      </QueryClientProvider>
    </I18nProvider>
  </StrictMode>,
);

// PWA: the service worker caches the app shell for production builds only. Under the Vite dev server
// it would serve stale modules and break HMR, so any leftover registration is removed there.
if ("serviceWorker" in navigator) {
  if (import.meta.env.PROD) {
    window.addEventListener("load", () => void navigator.serviceWorker.register("/sw.js"));
  } else {
    void navigator.serviceWorker.getRegistrations().then((rs) => rs.forEach((r) => void r.unregister()));
  }
}
