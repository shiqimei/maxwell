import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { createBrowserRouter, Outlet, RouterProvider } from "react-router-dom";

import { AppShell } from "@/app-shell";
import { TrajectoryProvider } from "@/components/app/trajectory-context";
import { TooltipProvider } from "@/components/ui/tooltip";
import { DatasetsPage } from "@/pages/datasets";
import { EvalsPage } from "@/pages/evals";
import { JobsPage } from "@/pages/jobs";
import { OverviewPage } from "@/pages/overview";
import { TasksPage } from "@/pages/tasks";
import { TrialsPage } from "@/pages/trials";

import "./index.css";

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
          { path: "/", element: <OverviewPage /> },
          { path: "/trials", element: <TrialsPage /> },
          { path: "/jobs", element: <JobsPage /> },
          { path: "/evals", element: <EvalsPage /> },
          { path: "/tasks", element: <TasksPage /> },
          { path: "/datasets", element: <DatasetsPage /> },
        ],
      },
    ],
  },
]);

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <QueryClientProvider client={queryClient}>
      <TooltipProvider delayDuration={250}>
        <RouterProvider router={router} />
      </TooltipProvider>
    </QueryClientProvider>
  </StrictMode>,
);
