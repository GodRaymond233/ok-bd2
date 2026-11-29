// 设备: is the game connected and how it is captured, the Starter wait, the window size, and
// the game start and exit options (user decision 2026-10-23: they live here, not in 设置).
import { useEffect, useState } from "react";
import { api, errorText } from "./api.ts";
import type { Core } from "./App.tsx";
import { ConfigForm } from "./ConfigForm.tsx";
import { sizeText, starterProgress, starterText } from "./device.ts";
import { CaptureOptions, WindowOptions } from "./DeviceOptions.tsx";
import { coreText, t } from "./i18n.ts";
import { AUTO_RESIZE_KEY, BASIC, DEVICE_KEYS, findGroup, pickFields } from "./settings.ts";
import type { ChildSessionState, GamePaths, WindowInfo } from "./types.ts";
import { Icon, PageHead, Toggle } from "./ui.tsx";
import { Preview } from "./Preview.tsx";

function Connection({ core }: { core: Core }) {
  const ui = core.ui;
  const device = core.device;
  const wait = ui?.starter_wait ?? null;

  let title;
  let detail;
  let extra = null;
  if (ui?.status.starting) {
    const progress = wait ? starterProgress(wait) : null;
    title = t("正在通过 Starter 启动游戏");
    detail = core.starterTask ? t("开始「{task}」时游戏没有运行，已通过 Starter 启动。", { task: coreText(core.starterTask) }) : t("游戏没有运行，已通过 Starter 启动。");
    extra = (
      <div className="wait" role="status">
        <div className="row">
          <b>{wait ? starterText(wait) : t("正在启动 Starter…")}</b>
          <span className="grow" />
          <button type="button" className="btn sm" onClick={() => void core.act(core.cancelStarter)}>
            {t("取消等待")}
          </button>
        </div>
        {progress !== null && (
          <div className="bar">
            <i style={{ width: `${Math.round(progress * 100)}%` }} />
          </div>
        )}
        {wait?.message && <div className="dsc">{coreText(wait.message.split("\n").slice(1).join(" ")) || t("请在 Starter 里完成操作，等待会自动继续。")}</div>}
      </div>
    );
  } else if (core.startError) {
    title = t("启动游戏失败");
    detail = core.startError;
    extra = (
      <>
        <div className="warnline">{t("常见原因：Starter 需要登录或更新、游戏被安全软件拦截。手动打开游戏后再开始，或检查下方的游戏位置。")}</div>
        <div className="row">
          <button type="button" className="btn sm" onClick={() => core.openLogs(null)}>
            {t("查看日志")}
          </button>
          <button type="button" className="btn sm subtle" onClick={core.dismissStartError}>
            {t("知道了")}
          </button>
        </div>
      </>
    );
  } else if (device?.connected) {
    title = t("已连接 {device}", { device: core.deviceName || "BrownDust II" });
    const interaction = ui?.interaction_methods.find((item) => item.selected)?.label ?? "";
    detail = `${t("截图 {method}", { method: core.captureText })}${interaction ? ` · ${t("交互 {method}", { method: coreText(interaction) })}` : ""}`;
  } else {
    title = t("未找到游戏窗口");
    detail = t("游戏没有运行。开始任务时会通过 Starter 自动启动游戏；也可以先手动打开游戏，再点「刷新窗口」。");
  }

  return (
    <div className="card conncard">
      <div className="main-col">
        <div className="big">
          <span className={device?.connected && !ui?.status.starting ? "d" : "d off"} />
          {title}
        </div>
        <div className="dsc">{detail}</div>
        {extra}
      </div>
      <Preview core={core} />
    </div>
  );
}

function Resolution({ core }: { core: Core }) {
  const [info, setInfo] = useState<WindowInfo | null>(null);
  const [target, setTarget] = useState<string>("");
  const [result, setResult] = useState<{ text: string; error: boolean } | null>(null);
  const [working, setWorking] = useState(false);
  const connected = Boolean(core.device?.connected);
  const deviceKey = JSON.stringify(core.device ?? null);

  useEffect(() => {
    let cancelled = false;
    api.window().then(
      (value) => {
        if (cancelled) {
          return;
        }
        setInfo(value);
        setTarget((current) => {
          if (current) {
            return current;
          }
          const inList = value.size && value.resolutions.some(([w, h]) => w === value.size?.[0] && h === value.size?.[1]);
          return (inList ? value.size : value.default)?.join("x") ?? "";
        });
      },
      () => undefined,
    );
    return () => {
      cancelled = true;
    };
  }, [deviceKey, result]);

  const apply = () => {
    const [width, height] = target.split("x").map(Number);
    setWorking(true);
    setResult(null);
    api.resizeWindow(width, height).then(
      (value) =>
        setResult({
          text: t(value.changed ? "已调整到 {size}" : "已经是 {size}", { size: sizeText([value.width, value.height]) }),
          error: false,
        }),
      (reason: unknown) => setResult({ text: t("调整失败：{reason}", { reason: errorText(reason) }), error: true }),
    ).finally(() => setWorking(false));
  };
  const running = Boolean(core.current) && !core.ui?.status.paused;
  const autoResize = pickFields(findGroup(core.settings ?? [], BASIC), [AUTO_RESIZE_KEY]);

  return (
    <div className="card devcard">
      <div className="bh">{t("分辨率")}</div>
      <div className="pad">
        <div className="row">
          <span className="dsc">{t("游戏画面")}</span>
          <b className="mono">{connected ? sizeText(info?.size) : "—"}</b>
          {connected && info?.size && (
            <span className={info.ratio_ok ? "chip ok" : "chip warn"}>{info.ratio_ok ? "16:9 ✓" : t("不是 16:9")}</span>
          )}
        </div>
        {connected && info?.size && !info.ratio_ok && (
          <div className="warnline">{t("识别按 16:9 设计，这个比例可能点错位置。调整到下面任一分辨率再开始。")}</div>
        )}
        <div className="row">
          <select className="select" value={target} aria-label={t("目标分辨率")} onChange={(event) => setTarget(event.target.value)}>
            {(info?.resolutions ?? []).map(([width, height]) => (
              <option key={`${width}x${height}`} value={`${width}x${height}`}>
                {sizeText([width, height])}
              </option>
            ))}
          </select>
          <button
            type="button"
            className="btn sm primary"
            disabled={!connected || running || working || Boolean(core.ui?.status.starting) || !target}
            onClick={apply}
          >
            {working ? t("正在调整…") : t("应用")}
          </button>
        </div>
        <div className="why">
          {running
            ? t("任务运行中：先在运行面板暂停，才能调整。")
            : t("调整游戏窗口的画面区域；屏幕放得下就转成窗口模式，放不下时保留无边框。失败会恢复原来的窗口。")}
        </div>
        {result && (
          <div className={result.error ? "ferr" : "saved"} role="status">
            {!result.error && <Icon name="check" />}
            {result.text}
          </div>
        )}
      </div>
      {autoResize.length > 0 && (
        <ConfigForm fields={autoResize} disabled={false} saveField={(key, value) => core.setSetting(BASIC, key, value)} />
      )}
    </div>
  );
}

function ChildSession({ core }: { core: Core }) {
  const [state, setState] = useState<ChildSessionState | null>(core.ui?.child_session ?? null);
  const [manual, setManual] = useState(false);
  const [working, setWorking] = useState(false);
  useEffect(() => {
    let cancelled = false;
    const refresh = () => { void api.childSession().then((value) => { if (!cancelled) setState(value); }, () => undefined); };
    refresh();
    const timer = setInterval(refresh, 3000);
    return () => { cancelled = true; clearInterval(timer); };
  }, []);
  if (!state) return null;
  const connectionStatus = state.ready ? "子会话已就绪"
    : state.occupied ? "分身桌面已被占用，请先在 ParaDesk 关闭分身桌面"
    : state.connection_failed ? "ParaDesk 启动失败，请检查 ParaDesk 设置"
    : state.viewer ? "正在等待 ParaDesk 分身就绪"
    : "尚未连接子会话";
  const locked = working || core.busy || Boolean(
    core.ui?.status.starting || core.ui?.maintenance || core.ui?.diagnostic_pause,
  );
  const act = (action: "enable" | "connect" | "disconnect" | "logoff") => {
    if (action === "logoff" && !window.confirm(t("注销会关闭子会话中的游戏，确定继续？"))) return;
    setWorking(true);
    void core.act(async () => setState(await api.childSessionAction(action, { manual, confirm: action === "logoff" })))
      .finally(() => setWorking(false));
  };
  return <div className="card devcard">
    <div className="bh">{t("Windows 子会话（实验）")}</div>
    <div className="pad stack">
      <div className="dsc">{t("通过 ParaDesk 打开分身桌面。若 MaaEnd 正在使用分身，请先在 ParaDesk 关闭桌面。")}</div>
      <label className="row">
        <input type="checkbox" checked={state.auto_open ?? false} disabled={locked} onChange={(event) => {
          const enabled = event.target.checked;
          setWorking(true);
          void core.act(async () => setState(await api.childSessionAction("auto-open", { enabled })))
            .finally(() => setWorking(false));
        }} />
        {t("启动游戏或任务时自动打开子窗口")}
      </label>
      {state.auto_open && <div className="dsc">{t("自动打开的子窗口允许手动操作。使用 UU 远程时，连接可能断开或切到子会话。")}</div>}
      <div role="status">{t(connectionStatus)}</div>
      <label className="row"><input type="checkbox" checked={manual} disabled={locked || state.viewer} onChange={(event) => setManual(event.target.checked)} />{t("允许在查看器中手动操作（游戏设置完成后用仅查看模式重连）")}</label>
      <div className="row">
        {!state.enabled && <button className="btn sm" disabled={locked} onClick={() => act("enable")}>{t("开启 Windows 子会话")}</button>}
        <button className="btn sm primary" disabled={locked || !state.enabled || state.viewer || state.occupied} onClick={() => act("connect")}>{t("连接查看器")}</button>
        <button className="btn sm" disabled={locked || !state.viewer} onClick={() => act("disconnect")}>{t("断开查看器")}</button>
        <button className="btn sm" disabled={locked || !state.ready} onClick={() => act("logoff")}>{t("注销并关闭游戏")}</button>
      </div>
      <div className="why">{t("子会话固定 1920 × 1080，请把游戏设为 16:9 全屏或无边框。关闭客户端或查看器会保留游戏；更新、卸载前请先注销子会话。")}</div>
    </div>
  </div>;
}

export function DevicePage({ core }: { core: Core }) {
  const ui = core.ui;
  const [paths, setPaths] = useState<GamePaths | null>(null);
  useEffect(() => {
    let cancelled = false;
    api.game().then(
      (value) => !cancelled && setPaths(value),
      () => undefined,
    );
    return () => {
      cancelled = true;
    };
  }, []);
  const locked = Boolean(core.current) || Boolean(ui?.status.starting);
  const lockReason = locked ? t("运行中或启动游戏时不能切换窗口、截图方式和交互方式。") : null;
  const basic = findGroup(core.settings ?? [], BASIC);
  const select = (action: () => Promise<unknown>) => void core.act(action);

  return (
    <div className="page device-page">
      <PageHead title={t("设备")} />
      <Connection core={core} />
      {ui?.child_session && <ChildSession core={core} />}
      <div className="grid2">
        <div className="stack">
          <div className="card devcard">
            <div className="bh">
              {t("游戏窗口")}
              <span className="grow" />
              <button type="button" className="btn sm" disabled={Boolean(ui?.status.starting)} onClick={() => select(core.refreshDevices)}>
                <Icon name="refresh" />
                {t("刷新窗口")}
              </button>
            </div>
            <WindowOptions core={core} locked={locked} notes />
            {lockReason && <div className="hidden-note">{lockReason}</div>}
          </div>
          <div className="card devcard">
            <div className="bh">
              {t("截图方式")}
              <span className="grow" />
              {ui?.capture_in_use && (
                <span className="dsc">
                  {t("正在使用")} <span className="chip info">{ui.capture_in_use}</span>
                </span>
              )}
            </div>
            <CaptureOptions core={core} locked={locked} notes />
            <div className="fld">
              <div className="lb">{t("交互方式")}</div>
              <div className="dsc">{ui?.child_session?.selected ? t("子会话专用鼠标输入") : t("BD2 专用，只有这一种。")}</div>
              <div className="ctrl">
                <span className="dsc">{coreText(ui?.interaction_methods.find((item) => item.selected)?.label ?? "—")}</span>
              </div>
            </div>
            <div className="fld">
              <div className="lb">{t("显示识别框")}</div>
              <div className="dsc">{t("在游戏窗口上显示识别区域。")}</div>
              <div className="ctrl"><Toggle checked={Boolean(ui?.overlay?.boxes)} label={t("显示识别框")}
                disabled={!ui || Boolean(ui.maintenance) || Boolean(ui.diagnostic_pause)}
                onChange={(value) => void core.act(() => api.setOverlay(value))} /></div>
            </div>
          </div>
        </div>
        <div className="stack">
          {!ui?.child_session?.selected && <Resolution core={core} />}
          <div className="card devcard">
            <div className="bh">{t("游戏启动与退出")}</div>
            <ConfigForm fields={pickFields(basic, DEVICE_KEYS)} disabled={false} saveField={(key, value) => core.setSetting(BASIC, key, value)}>
              <div className="fld">
                <div className="lb">{t("游戏位置")}</div>
                <div className="dsc mono path">{paths?.game || t("没有找到")}</div>
                <div className="ctrl">
                  <span className="chip">{t("自动检测")}</span>
                </div>
              </div>
              <div className="fld">
                <div className="lb">Starter</div>
                <div className="dsc mono path">{paths?.launcher || t("没有找到")}</div>
                <div className="ctrl">
                  <span className="chip">{t("自动检测")}</span>
                </div>
              </div>
            </ConfigForm>
          </div>
        </div>
      </div>
    </div>
  );
}
