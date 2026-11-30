// The desktop client: the window frame (sidebar and run bar) and the page inside it.
import { type CSSProperties, useCallback, useEffect, useMemo, useRef, useState } from "react";
import appIcon from "../../../icons/icon.png";
import { api, errorText } from "./api.ts";
import { ConnectionPill } from "./ConnectionPill.tsx";
import { connectEvents } from "./events.ts";
import { versionText } from "./format.ts";
import { applyLanguage, coreText, currentLanguage, type Language, type LanguagePreference, languagePreference, t } from "./i18n.ts";
import { DevicePage } from "./DevicePage.tsx";
import { appendRecords, LOG_LIMIT, type LogRecord, parseLog, recordsFromEvent } from "./logs.ts";
import { LogsPage } from "./LogsPage.tsx";
import { RecordsPage } from "./OtherPages.tsx";
import { ReportPage } from "./ReportPage.tsx";
import { type DockRun, RunDock } from "./RunDock.tsx";
import { childRuns, isActive, sealOf, shutdownSeconds } from "./run.ts";
import { ScriptsPage } from "./ScriptsPage.tsx";
import { SettingsPage } from "./SettingsPage.tsx";
import { clampRailWidth, maximumRailWidth, rememberDockExpanded, rememberRailWidth, shellSettingsKey, storedDockExpanded, storedRailWidth } from "./settings.ts";
import { captureSummary, type Notice, noticeFromEvent } from "./state.ts";
import { TasksPage } from "./TasksPage.tsx";
import { TemplatesPage } from "./TemplatesPage.tsx";
import { ToolsPage } from "./ToolsPage.tsx";
import { DailyPage, OVERVIEW } from "./DailyPage.tsx";
import { type BatchRun, withBatchConfig } from "./today.ts";
import type {
  CaptureUi,
  DesktopInfo,
  Device,
  HistoryRun,
  HuntBook,
  ReportState,
  SettingsGroup,
  ShellBridge,
  TaskPayload,
  TodayItem,
  TodaySummary,
} from "./types.ts";
import { ConfirmDialog, Icon, RailDivider, useSlider } from "./ui.tsx";

declare global {
  interface Window {
    okbd2Shell?: ShellBridge;
  }
}

export type Page = "daily" | "tasks" | "records" | "logs" | "scripts" | "templates" | "tools" | "device" | "settings" | "report";

export interface Core {
  ui: CaptureUi | null;
  tasks: TaskPayload[];
  today: TodaySummary | null;
  info: DesktopInfo | null;
  /** ok-script's global settings; null until loaded. */
  settings: SettingsGroup[] | null;
  /** The last log records: the log file's tail at start, then the live ones. */
  logs: LogRecord[];
  /** Seconds since the epoch; ticks every second while a run is active. */
  now: number;
  current: string | null;
  /** A task runs or waits in the queue, or the game is starting. */
  busy: boolean;
  /** Why starting a task is refused right now, if it is. */
  startBlocked: string | null;
  homeTaskStartBlocked: string | null;
  batchRun: BatchRun | null;
  allDone: boolean;
  device: Device | null;
  deviceName: string;
  captureText: string;
  /** Changes whenever a task finishes, so run lists refetch. */
  historyVersion: number;
  /** The task waiting for the game while it starts. */
  starterTask: string | null;
  /** Why the last game start failed, until dismissed or the next start. */
  startError: string | null;
  childStage: (item: TodayItem) => string;
  act: (action: () => Promise<unknown>) => Promise<boolean>;
  setConfig: (task: string, key: string, value: unknown) => Promise<TaskPayload>;
  saveHuntPlans: (task: string, book: HuntBook, revision: string) => Promise<TaskPayload>;
  resetTask: (task: string) => Promise<TaskPayload>;
  startTask: (task: string) => Promise<TaskPayload>;
  startDaily: (mode: "all" | "incomplete") => Promise<TaskPayload>;
  taskAction: (task: string, action: "pause" | "resume" | "stop" | "enable" | "disable") => Promise<TaskPayload>;
  history: (task: string, limit: number) => Promise<HistoryRun[]>;
  refreshDevices: () => Promise<unknown>;
  selectDevice: (id: string) => Promise<unknown>;
  selectCapture: (id: string) => Promise<unknown>;
  cancelStarter: () => Promise<unknown>;
  dismissStartError: () => void;
  setSetting: (group: string, key: string, value: unknown) => Promise<void>;
  resetSettings: (group: string) => Promise<void>;
  tool: (action: "capture" | "export-logs" | "install-folder" | "log-folder" | "screenshot-folder") => Promise<unknown>;
  openLogsFolder: () => Promise<void>;
  /** An information toast. */
  notify: (text: string) => void;
  /** The choice in 设置: a language, or follow the system. */
  language: LanguagePreference;
  setLanguage: (language: LanguagePreference) => Promise<void>;
  navigate: (page: Page) => void;
  /** 任务, showing this task; 一键完成日常 itself opens its own page. */
  openTask: (name: string) => void;
  /** 一键完成日常, showing this child (by its key), or the run as a whole. */
  openDaily: (key?: string) => void;
  /** The logs page, showing only this run when given. */
  openLogs: (run: HistoryRun | null) => void;
}

const REFRESH_EVENTS = new Set(["task", "task_done", "task_list_updated", "executor_paused", "executor_exclusive", "bd2_failure_report"]);
// Game start progress only changes the capture state (status.starting, starter_wait).
const CAPTURE_EVENTS = new Set(["starting_emulator", "starter_wait", "adb_devices"]);

// The run bar already shows what runs and for how long; the details open on request.
const initialDockExpanded = () => storedDockExpanded() ?? false;

// The sidebar's sections follow ok-script 3's (ok/ui/qt/MainWindow.py): 运行, 游戏, 开发, with
// 设置 and the report pinned to the bottom.
const NAV: { page: Page; label: string; icon: string }[] = [
  { page: "daily", label: "日常", icon: "bolt" },
  { page: "tasks", label: "任务", icon: "tasks" },
  { page: "records", label: "记录", icon: "history" },
  { page: "logs", label: "日志", icon: "logs" },
];
const NAV_GAME: typeof NAV = [
  { page: "device", label: "设备", icon: "device" },
];
const NAV_TOOLS: typeof NAV = [
  { page: "tools", label: "工具", icon: "target" },
];
const NAV_SCRIPTS: typeof NAV = [
  { page: "scripts", label: "脚本", icon: "script" },
  { page: "templates", label: "模板", icon: "image" },
];
const NAV_PINNED: typeof NAV = [
  { page: "settings", label: "设置", icon: "settings" },
  { page: "report", label: "问题报告", icon: "report" },
];

export function App() {
  const [ui, setUi] = useState<CaptureUi | null>(null);
  const [tasks, setTasks] = useState<TaskPayload[]>([]);
  const [todaySnapshot, setToday] = useState<TodaySummary | null>(null);
  const today = useMemo(() => withBatchConfig(todaySnapshot, tasks), [todaySnapshot, tasks]);
  const [info, setInfo] = useState<DesktopInfo | null>(null);
  const [updateAvailable, setUpdateAvailable] = useState(false);
  const nextUpdateCheck = useRef(Date.now() + 30_000);
  const [logs, setLogs] = useState<LogRecord[]>([]);
  const [settings, setSettings] = useState<SettingsGroup[] | null>(null);
  const [reportState, setReportState] = useState<ReportState | null>(null);
  const [failureWorking, setFailureWorking] = useState(false);
  const [startError, setStartError] = useState<string | null>(null);
  const [logFocus, setLogFocus] = useState<HistoryRun | null>(null);
  const [coreError, setCoreError] = useState<string | null>(null);
  const [eventsConnected, setEventsConnected] = useState(false);
  const [everConnected, setEverConnected] = useState(false);
  const [toast, setToast] = useState<Notice | null>(null);
  const [page, setPage] = useState<Page>("daily");
  const [language, setLanguageChoice] = useState<LanguagePreference>(languagePreference);
  const [shownLanguage, setShownLanguage] = useState<Language>(currentLanguage);
  const languageRevision = useRef(0);
  useEffect(() => {
    console.info("okbd2: ui mounted");
    const controller = new AbortController();
    const revision = languageRevision.current;
    void api.language(controller.signal).then((state) => {
      if (controller.signal.aborted || revision !== languageRevision.current) return;
      applyLanguage(state);
      setLanguageChoice(languagePreference());
      setShownLanguage(currentLanguage());
      console.info("okbd2: language loaded");
    }).catch(() => {
      if (!controller.signal.aborted) console.info("okbd2: language unavailable");
    });
    return () => controller.abort();
  }, []);
  const rail = useSlider<HTMLElement>('.nav[aria-current="page"]', `${page}:${shownLanguage}`);
  const [railWidth, setRailWidth] = useState(storedRailWidth);
  const [viewportWidth, setViewportWidth] = useState(() => window.innerWidth);
  const railMaximum = maximumRailWidth(viewportWidth);
  const visibleRailWidth = clampRailWidth(railWidth, railMaximum);
  useEffect(() => {
    const resize = () => setViewportWidth(window.innerWidth);
    window.addEventListener("resize", resize);
    return () => window.removeEventListener("resize", resize);
  }, []);
  const [selectedTask, setSelectedTask] = useState<string | null>(null);
  const [detailOpen, setDetailOpen] = useState(false);
  const [dailySelected, setDailySelected] = useState<string | null>(null);
  const [dailyDetailOpen, setDailyDetailOpen] = useState(false);
  const [dailyPinned, setDailyPinned] = useState(false);
  const [now, setNow] = useState(() => Date.now() / 1000);
  const [historyVersion, setHistoryVersion] = useState(0);
  const [dockName, setDockName] = useState<string | null>(null);
  const [dockDismissed, setDockDismissed] = useState(false);
  const [dockRecord, setDockRecord] = useState<HistoryRun | null>(null);
  const [shutdownSeen, setShutdownSeen] = useState<number | null>(null);
  const [dockExpanded, setDockExpanded] = useState(initialDockExpanded);
  const refreshTimer = useRef<ReturnType<typeof setTimeout> | null>(null);
  const taskRevision = useRef(0);
  const uiRevision = useRef(0);
  // Each counter names the newest read of its part, so a late response never undoes a newer one.
  const fullSequence = useRef(0);
  const taskSequence = useRef(0);

  const applyTasks = useCallback((sequence: number, revision: number, taskList: TaskPayload[], summary: TodaySummary) => {
    if (sequence !== taskSequence.current) return;
    // A refresh started before a save must not overwrite the saved task response.
    if (revision === taskRevision.current) {
      setTasks(taskList);
    }
    setToday(summary);
  }, []);

  const refresh = useCallback(async () => {
    const sequence = ++fullSequence.current;
    const uiRead = uiRevision.current;
    const tasksRead = ++taskSequence.current;
    const revision = taskRevision.current;
    try {
      const [capture, taskList, summary, desktop, groups, report] = await Promise.all([
        api.capture(),
        api.tasks(),
        api.today(),
        api.info(),
        api.settings(),
        api.reportState(),
      ]);
      applyTasks(tasksRead, revision, taskList, summary);
      if (sequence !== fullSequence.current) return;
      if (uiRead === uiRevision.current) setUi(capture);
      setInfo(desktop);
      setSettings(groups);
      setReportState(report);
      setCoreError(null);
    } catch (reason) {
      if (sequence === fullSequence.current) setCoreError(errorText(reason));
    }
  }, [applyTasks]);

  /** What changes while a task runs: its info (the batch's current child) and today's list. */
  const refreshRun = useCallback(async () => {
    const tasksRead = ++taskSequence.current;
    const revision = taskRevision.current;
    try {
      const uiRead = uiRevision.current;
      const [taskList, summary, status] = await Promise.all([api.tasks(), api.today(), api.status()]);
      applyTasks(tasksRead, revision, taskList, summary);
      if (uiRead === uiRevision.current) {
        setUi((previous) => previous && { ...previous, status });
      }
    } catch {
      // The next read or the event stream reports a lost core.
    }
  }, [applyTasks]);

  const scheduleRefresh = useCallback(() => {
    if (refreshTimer.current !== null) {
      return;
    }
    refreshTimer.current = setTimeout(() => {
      refreshTimer.current = null;
      void refresh();
    }, 300);
  }, [refresh]);

  useEffect(() => {
    let connection: { close(): void } | null = null;
    let cancelled = false;
    void (async () => {
      await refresh();
      try {
        const file = await api.logs();
        if (!cancelled) {
          setLogs((current) => appendRecords(parseLog(file.text).slice(-LOG_LIMIT), current));
        }
      } catch {
        // the log file is optional on a fresh install
      }
      const capture = await api.capture().catch(() => null);
      if (cancelled || !capture) {
        return;
      }
      connection = connectEvents(
        capture.event_session_key,
        (payload) => {
          const records = recordsFromEvent(payload, Date.now() / 1000);
          if (records.length) {
            setLogs((current) => appendRecords(current, records));
          }
          if (payload.event === "starting_emulator" && Array.isArray(payload.args)) {
            const [done, error] = payload.args;
            if (!done) {
              setStartError(null);
            } else if (typeof error === "string" && error) {
              setStartError(error);
            }
          }
          if (CAPTURE_EVENTS.has(payload.event)) {
            const uiRead = uiRevision.current;
            void api.capture().then((next) => {
              if (uiRead === uiRevision.current) setUi(next);
            }, () => undefined);
          }
          if (payload.ui) {
            uiRevision.current += 1;
            setUi(payload.ui);
          }
          const notice = noticeFromEvent(payload);
          if (notice) {
            setToast(notice);
          }
          if (payload.event === "task_done" || (payload.event === "task" && payload.ui?.status.current_task === null)) {
            setHistoryVersion((version) => version + 1);
          }
          if (REFRESH_EVENTS.has(payload.event) || payload.resync) {
            scheduleRefresh();
          }
        },
        (connected) => {
          setEventsConnected(connected);
          if (connected) {
            setEverConnected(true);
            scheduleRefresh();
          }
        },
      );
      void api.uiReady().catch(() => undefined);
    })();
    return () => {
      cancelled = true;
      connection?.close();
    };
  }, [refresh, scheduleRefresh]);

  useEffect(() => {
    if (!toast) {
      return;
    }
    const timer = setTimeout(() => setToast(null), 6000);
    return () => clearTimeout(timer);
  }, [toast]);

  const current = ui?.status.current_task ?? null;
  const loginName = tasks.find((task) => task.class_name === "AutoLoginTask")?.name;
  const followed = current ?? (loginName && tasks.some((task) => task.waiting_for === loginName) ? loginName : null);
  const starting = Boolean(ui?.status.starting);

  // The run panel follows the task that ran last; a new run brings it back after a dismissal.
  useEffect(() => {
    if (followed) {
      setDockName(followed);
      setDockDismissed(false);
      setDockRecord(null);
      setShutdownSeen(null);
    }
  }, [followed]);

  const dockTask = dockName ? tasks.find((task) => task.name === dockName) : undefined;
  const dockSeal = dockTask ? sealOf(dockTask, current, tasks.some((t) => t.waiting_for === dockName)) : null;
  const dockActive = dockSeal !== null && isActive(dockSeal);

  // Task info changes do not emit lifecycle events, including batch child transitions.
  useEffect(() => {
    if (!dockActive) return;
    let cancelled = false;
    let timer: ReturnType<typeof setTimeout>;
    const poll = async () => {
      await refreshRun();
      if (!cancelled) timer = setTimeout(() => void poll(), 1000);
    };
    timer = setTimeout(() => void poll(), 1000);
    return () => { cancelled = true; clearTimeout(timer); };
  }, [dockActive, refreshRun]);

  useEffect(() => {
    const timer = setInterval(() => setNow(Date.now() / 1000), dockActive ? 1000 : 30_000);
    setNow(Date.now() / 1000);
    return () => clearInterval(timer);
  }, [dockActive]);

  // Once a run ends, its duration comes from the run record the core wrote.
  const dockStart = dockTask?.start_time ?? 0;
  useEffect(() => {
    if (!dockName || dockActive) {
      return;
    }
    let cancelled = false;
    api.history(dockName, 1).then(
      (runs) => {
        const run = runs[0];
        if (!cancelled && run && run.finished >= dockStart - 1) {
          setDockRecord(run);
        }
      },
      () => undefined,
    );
    return () => {
      cancelled = true;
    };
  }, [dockName, dockActive, dockStart, historyVersion]);

  // The shell applies the tray and hotkey settings, and any settings tab can reset them.
  const shellSettings = shellSettingsKey(settings);
  useEffect(() => {
    if (shellSettings) {
      window.okbd2Shell?.desktop?.().catch(() => undefined);
    }
  }, [shellSettings]);

  const shutdownTotal = dockTask && !dockActive ? shutdownSeconds(dockTask) : null;
  useEffect(() => {
    if (shutdownTotal !== null && shutdownSeen === null) {
      setShutdownSeen(Date.now() / 1000);
    }
  }, [shutdownTotal, shutdownSeen]);

  const batch = today?.batch ? tasks.find((task) => task.name === today.batch?.name) : undefined;
  const showRun = Boolean(dockTask && dockSeal && !dockDismissed);
  const batchRun = useMemo<BatchRun | null>(() => {
    if (!showRun || !batch || !dockSeal || dockTask?.name !== batch.name || !today) {
      return null;
    }
    return { batch, seal: dockSeal, runs: childRuns(batch, today.items.filter((item) => item.enabled), dockSeal) };
  }, [showRun, batch, dockSeal, dockTask, today]);

  const dockRun: DockRun | null =
    showRun && dockTask && dockSeal
      ? {
          task: dockTask,
          seal: dockSeal,
          record: dockRecord,
          shutdownLeft:
            shutdownTotal !== null && shutdownSeen !== null ? Math.max(0, shutdownTotal - (now - shutdownSeen)) : null,
        }
      : null;

  const queued = tasks.find((task) => !task.trigger && task.enabled && task.name !== current);
  const busy = Boolean(current) || Boolean(queued) || starting || Boolean(ui?.diagnostic_pause) || Boolean(ui?.maintenance) || Boolean(ui?.tools_busy);
  useEffect(() => {
    const timer = setInterval(() => {
      if (!info || busy || Date.now() < nextUpdateCheck.current) return;
      nextUpdateCheck.current = Date.now() + 24 * 60 * 60 * 1000;
      void api.updates().then((result) => setUpdateAvailable(result.update_available),
        (error) => console.info("检查更新失败", errorText(error)));
    }, 5000);
    return () => clearInterval(timer);
  }, [info, busy]);
  const legacy = info && info.legacy_instances.length > 0 ? info.legacy_instances : null;
  const startBlocked = ui?.maintenance ? t("正在准备更新或恢复备份") : ui?.tools_busy
    ? t("调试操作正在进行，请等待或停止后再试") : ui?.diagnostic_pause
    ? t("请先完成或取消问题报告")
    : legacy
    ? t("旧版 ok-bd2 正在运行，请先关闭它")
    : starting
      ? t("正在启动游戏")
      : busy
        ? t("正在运行 {task}", { task: coreText(current ?? queued?.name ?? "") })
        : null;
  const devices = ui?.devices ?? [];
  const device = devices.find((item) => item.selected) ?? devices[0] ?? null;
  const taking = today?.items.filter((item) => item.enabled) ?? [];

  const act = useCallback(
    async (action: () => Promise<unknown>) => {
      try {
        await action();
        return true;
      } catch (reason) {
        setToast({ text: errorText(reason), error: true });
        return false;
      } finally {
        scheduleRefresh();
      }
    },
    [scheduleRefresh],
  );

  const replaceGroup = useCallback((updated: SettingsGroup) => {
    setSettings((groups) => groups?.map((group) => (group.name === updated.name ? updated : group)) ?? [updated]);
  }, []);

  const replaceTask = useCallback((updated: TaskPayload) => {
    taskRevision.current += 1;
    setTasks((list) => list.map((task) => (task.name === updated.name ? updated : task)));
    return updated;
  }, []);

  const core: Core = {
    ui,
    tasks,
    today,
    info,
    settings,
    logs,
    now,
    current,
    busy,
    startBlocked,
    homeTaskStartBlocked: !queued && !starting && !legacy && !ui?.maintenance && !ui?.tools_busy &&
      !ui?.diagnostic_pause && tasks.some((task) => task.name === current && task.class_name === "AutoLoginTask")
      ? null : startBlocked,
    batchRun,
    allDone: taking.length > 0 && taking.every((item) => item.done),
    device,
    deviceName: device ? device.label.split("：").slice(1).join("：") || device.label : "",
    captureText: ui ? captureSummary(ui) : "",
    historyVersion,
    starterTask: starting ? (queued?.name ?? null) : startError ? (queued?.name ?? null) : null,
    startError,
    childStage: (item) => {
      const child = tasks.find((task) => task.name === item.name);
      const stage = String(child?.info["当前子任务"] || child?.info["状态"] || "");
      return stage === "-" ? "" : coreText(stage.replace(/。$/, ""));
    },
    act,
    setConfig: async (task, key, value) => {
      const updated = replaceTask(await api.setTaskConfig(task, key, value));
      scheduleRefresh();
      return updated;
    },
    saveHuntPlans: async (task, book, revision) => {
      const updated = replaceTask(await api.saveHuntPlans(task, book, revision));
      scheduleRefresh();
      return updated;
    },
    resetTask: async (task) => replaceTask(await api.resetTaskConfig(task)),
    startTask: api.startTask,
    startDaily: api.startDaily,
    taskAction: (task, action) => api.taskAction(task, action),
    history: api.history,
    refreshDevices: api.refreshDevices,
    selectDevice: async (id) => setUi(await api.selectDevice(id)),
    selectCapture: async (id) => setUi(await api.selectCapture(id)),
    cancelStarter: async () => {
      const result = await api.cancelStarter();
      if (!result.cancelled) throw new Error(t("当前没有可取消的启动等待，请稍后重试或停止任务"));
      return result;
    },
    dismissStartError: () => setStartError(null),
    setSetting: async (group, key, value) => replaceGroup(await api.setSetting(group, key, value)),
    resetSettings: async (group) => replaceGroup(await api.resetSettings(group)),
    tool: api.tool,
    openLogsFolder: async () => {
      await window.okbd2Shell?.openLogsFolder();
    },
    notify: (text) => setToast({ text, error: false }),
    language,
    setLanguage: async (next) => {
      const revision = ++languageRevision.current;
      const state = await api.setLanguage(next);
      if (languageRevision.current !== revision) return;
      applyLanguage(state);
      setLanguageChoice(next);
      setShownLanguage(currentLanguage());
    },
    openLogs: (run) => {
      setLogFocus(run);
      setPage("logs");
    },
    navigate: (target) => {
      setPage(target);
      if (target === "logs") {
        setLogFocus(null);
      }
      if (target === "tasks") {
        setDetailOpen(false);
      }
      if (target === "daily") {
        setDailyDetailOpen(false);
        setDailyPinned(false);
      }
    },
    openTask: (name) => {
      if (name === today?.batch?.name) {
        setDailySelected(OVERVIEW);
        setDailyDetailOpen(true);
        setDailyPinned(true);
        setPage("daily");
        return;
      }
      setSelectedTask(name);
      setDetailOpen(true);
      setPage("tasks");
    },
    openDaily: (key) => {
      setDailySelected(key ?? OVERVIEW);
      setDailyDetailOpen(key !== undefined);
      setDailyPinned(key !== undefined);
      setPage("daily");
    },
  };

  const failure = reportState?.failure_prompt;
  const respondFailure = async (generate: boolean) => {
    if (!failure || failureWorking) return;
    setFailureWorking(true);
    await act(async () => {
      const report = await api.respondFailure(failure.run, generate);
      fullSequence.current += 1;
      setReportState(report);
      if (generate) setPage("report");
    });
    setFailureWorking(false);
  };

  const setExpanded = (expanded: boolean) => {
    setDockExpanded(expanded);
    rememberDockExpanded(expanded);
  };

  const navItem = (item: (typeof NAV)[number]) => (
    <button
      key={item.page}
      type="button"
      className="nav"
      aria-current={page === item.page ? "page" : undefined}
      title={t(item.label)}
      onClick={() => core.navigate(item.page)}
    >
      <Icon name={item.icon} />
      <span className="tx">{t(item.label)}</span>
      {item.page === "settings" && updateAvailable && <span aria-label={t("有新版本")}>●</span>}
    </button>
  );

  let content;
  switch (page) {
    case "tasks":
      content = (
        <TasksPage
          core={core}
          selected={selectedTask}
          detailOpen={detailOpen}
          onSelect={(name) => {
            setSelectedTask(name);
            setDetailOpen(true);
          }}
          onBack={() => setDetailOpen(false)}
        />
      );
      break;
    case "records":
      content = <RecordsPage core={core} />;
      break;
    case "report":
      content = <ReportPage key={reportState?.session_id ?? "manual"} core={core} />;
      break;
    case "logs":
      content = <LogsPage core={core} focus={logFocus} onFocus={setLogFocus} />;
      break;
    case "scripts":
      content = <ScriptsPage core={core} />;
      break;
    case "templates":
      content = <TemplatesPage core={core} />;
      break;
    case "tools":
      content = <ToolsPage core={core} />;
      break;
    case "device":
      content = <DevicePage core={core} />;
      break;
    case "settings":
      content = <SettingsPage core={core} />;
      break;
    default:
      content = (
        <DailyPage
          core={core}
          selected={dailySelected}
          pinned={dailyPinned}
          detailOpen={dailyDetailOpen}
          onSelect={(key) => {
            setDailySelected(key);
            setDailyDetailOpen(true);
          }}
          onBack={() => setDailyDetailOpen(false)}
        />
      );
  }

  return (
    <div
      // The new text reaches everything below, including what its pages computed once.
      key={shownLanguage}
      className="app"
      style={{ "--rail-w": `${visibleRailWidth}px` } as CSSProperties}
      data-core={coreError ? "error" : ui ? "ok" : "loading"}
      data-events={eventsConnected ? "connected" : "disconnected"}
      data-tasks={tasks.filter((task) => task.visible).length}
    >
      {coreError && (
        <div className="banner error" role="alert">
          <Icon name="alert" />
          <b>{t("无法连接后台服务")}</b>
          <span className="t">{coreError}</span>
          <button type="button" className="btn sm" onClick={() => void refresh()}>
            {t("重试")}
          </button>
        </div>
      )}
      {info?.version_change && <div className="banner info" role="status">
        <span className="t">{t("版本已切换")} {info.version_change.previous} → {info.version_change.current}
          {info.version_change.notes && <span>{info.version_change.notes}</span>}</span>
        <button className="btn sm" onClick={() => void act(async () => {
          await api.versionShown();
          setInfo((value) => value ? { ...value, version_change: null } : value);
        })}>{t("知道了")}</button>
      </div>}
      {updateAvailable && page !== "settings" && <div className="banner info" role="status">
        <span className="t">{t("有新版本可用")}</span>
        <button className="btn sm" onClick={() => core.navigate("settings")}>{t("查看更新")}</button>
      </div>}
      {legacy && (
        <div className="banner warning" role="alert">
          <Icon name="alert" />
          <b>{t("旧版 ok-bd2 正在运行")}</b>
          <span className="t">
            {legacy.map((item) => coreText(item.description)).join(t("；"))}
            {t("。两个版本不能同时控制游戏，开始任务前请先关闭它。")}
          </span>
          <button type="button" className="btn sm" onClick={() => void refresh()}>
            {t("重新检查")}
          </button>
        </div>
      )}
      {ui?.diagnostic_pause && page !== "report" && <div className="banner info" role="status">
        <span className="t">{t("问题报告正在保留现场，任务保持暂停。")}</span>
        <button className="btn sm" onClick={() => core.navigate("report")}>{t("返回问题报告")}</button>
      </div>}
      {info?.launcher?.outdated && (
        <div className="banner warning" role="alert">
          <Icon name="alert" />
          <b>{t("启动器版本过旧")}</b>
          <span className="t">{t("当前启动器不支持检查更新，以后的版本也装不上。请从下载页重新下载安装（配置和记录会保留）。")}</span>
          <a className="btn sm" href="https://github.com/GodRaymond233/ok-bd2/releases/latest" target="_blank" rel="noreferrer">
            {t("打开下载页")}
          </a>
        </div>
      )}
      {everConnected && !eventsConnected && !coreError && (
        <div className="banner info" role="status">
          <Icon name="refresh" />
          <span className="t">{t("与后台服务的连接中断，正在重新连接…")}</span>
        </div>
      )}
      <div className="app-body">
        <nav id="navigation-rail" className="rail slides" ref={rail} aria-label={t("主导航")}>
          <div className="id">
            <img className="avatar" src={appIcon} alt="" />
            <span className="txt">
              <div className="nm">ok-bd2</div>
              <div className="ver">{info ? versionText(info.core_version) : "…"}</div>
            </span>
          </div>
          <div className="nav-sec">{t("运行")}</div>
          {NAV.map(navItem)}
          <div className="nav-sec">{t("游戏")}</div>
          {NAV_GAME.map(navItem)}
          <div className="nav-sec">{t("开发")}</div>
          {NAV_TOOLS.map(navItem)}
          {info?.custom_scripts && NAV_SCRIPTS.map(navItem)}
          <div className="foot">{NAV_PINNED.map(navItem)}</div>
        </nav>
        <RailDivider width={visibleRailWidth} maximum={railMaximum} onResize={setRailWidth} onCommit={rememberRailWidth} />
        <div className="workspace">
          <header className="runbar">
            <ConnectionPill core={core} />
            <RunDock
              core={core}
              run={dockRun}
              logs={logs}
              expanded={dockExpanded}
              onExpand={setExpanded}
              onDismiss={() => setDockDismissed(true)}
            />
          </header>
          <main className="main">{content}</main>
        </div>
      </div>
      {toast && (
        <div className={toast.error ? "toast" : "toast info"} role={toast.error ? "alert" : "status"}>
          <Icon name={toast.error ? "alert" : "info"} />
          <span>{toast.text}</span>
          <button type="button" className="btn subtle sm icon" aria-label={t("关闭")} onClick={() => setToast(null)}>
            <Icon name="x" />
          </button>
        </div>
      )}
      {failure && !busy && <ConfirmDialog
        title={t("任务执行失败")}
        confirm={t("生成问题报告")}
        cancel={t("暂不生成")}
        defaultCancel
        disabled={failureWorking}
        onConfirm={() => void respondFailure(true)}
        onCancel={() => void respondFailure(false)}
      >
        <p>{t("{task}执行结束，存在失败。是否生成问题报告？", { task: coreText(failure.task_name) })}</p>
        {failure.failed && failure.failed !== "-" && <p>{t("失败项目：{tasks}", { tasks: coreText(failure.failed) })}</p>}
        <p>{t("报告会自动附带已保存的故障截图。")}</p>
      </ConfirmDialog>}
    </div>
  );
}
