"""Record interrupted runs around ok-script's executor cleanup.

The framework emits task_done only on normal returns. BD2 also persists stopped
and failed runs without treating them as completed daily work.
"""

import time

from ok.child_session.client import AgentClient
from ok.core.events import communicate
from ok.core.notifications import alert_error, alert_info
from ok.device.interaction_methods.child_session import ChildSessionInteraction
from ok.task.exceptions import (
    CaptureException,
    FinishedException,
    HotkeyConfigException,
    TaskDisabledException,
)
from ok.task.TaskExecutor import TaskExecutor
from ok.util.logger import Logger
from ok.util.process import prevent_sleeping

from src.compat.child_session import ChildSessionInputStopped
from src.tasks.login_gate import defer_until_login
from src.ui.task_icons import FAILURE_PROMPT_OPTION
from src.utils.topmost_alert import show_task_failure_alert

logger = Logger.get_logger(__name__)


def _exit_after_task_message(task, result):
    from src.tasks.BaseBD2Task import task_info_snapshot
    from src.tasks.run_history import is_successful_run

    info = task_info_snapshot(task)
    failed = result is False or (bool(info) and not is_successful_run(info))
    message = ("任务未成功完成，按设置退出游戏和应用。" if failed
               else "任务已成功完成，按设置退出游戏和应用。")
    return message, failed


def _pin_child_game(executor):
    interaction = getattr(executor, "interaction", None)
    if not isinstance(interaction, ChildSessionInteraction):
        return None
    # A dedicated connection lets the agent restore Z-order even on host exit.
    client = AgentClient(interaction.client.project_dir)
    try:
        if client.call("task_topmost").get("ok"):
            return client
    except Exception as error:
        logger.warning(f"子桌面游戏置顶不可用，请检查分身代理版本: {error}")
    client.close()
    return None


def _acquire_initial_frame(executor, cycled, is_trigger_task) -> bool:
    if not cycled and executor._frame is not None:
        return False
    try:
        frame = executor.next_frame(time_out=4)
    except CaptureException as error:
        if not is_trigger_task:
            raise
        logger.warning(f"trigger frame unavailable, skip this cycle: {error}")
        communicate.capture_error.emit()
        frame = None
    if frame is None and is_trigger_task:
        logger.info("no frame available, skip remaining trigger tasks")
        executor.trigger_task_index = len(executor.trigger_tasks) - 1
        return True
    return False


def _run_onetime_task(task, record_finished_task, run_state):
    prevent_sleeping(True)
    try:
        logger.debug(f"start running onetime_task {task.name}")
        result = task.run()
        run_state["returned"] = True
        record_finished_task(task, result)
        finish_at_home = getattr(task, "finish_gameplay_at_home", None)
        if finish_at_home is not None:
            try:
                finish_at_home()
            except (TaskDisabledException, FinishedException):
                raise
            except Exception as error:
                logger.warning(f"{task.name}结束后回主页失败: {error}")
        logger.debug(f"end running onetime_task {task.name}")
    finally:
        returned = run_state["returned"]
        try:
            prevent_sleeping(False)
            if returned:
                task.disable()
        finally:
            if returned:
                communicate.task_done.emit(task)
    return result


def _handle_exit_after_task(executor, task, result) -> None:
    if not (task.exit_after_task or task.config.get("Exit After Task")):
        return
    message, failed = _exit_after_task_message(task, result)
    if failed:
        logger.error(message)
        alert_error(message)
    else:
        logger.info(message)
        alert_info(message)
    time.sleep(5)
    executor.device_manager.stop_hwnd()
    time.sleep(5)
    communicate.quit.emit()


def _handle_task_disabled(executor, task, is_trigger_task, returned, error) -> None:
    logger.info(f"TaskDisabledException, continue {task}")
    if not is_trigger_task:
        # As in ok-script 3.0.10: a one-time task that raised it itself is
        # finished, otherwise the executor would pick it again; trigger tasks
        # keep their enabled setting.
        task.disable()
    if not is_trigger_task:
        task._last_run_failed = True
    uncertain_input = isinstance(error, ChildSessionInputStopped)
    if uncertain_input:
        task.info_set("Error", str(error))
    if not returned:
        _record_interrupted(task, is_trigger_task, "失败" if uncertain_input else "已中止")
    executor._finish_task(task, is_trigger_task)
    notify_text = str(error) if uncertain_input else "Stopped"
    communicate.notification.emit(
        notify_text, task.name, uncertain_input, False, None, None, None
    )


def _handle_task_exception(executor, task, is_trigger_task, returned, error) -> None:
    if isinstance(error, CaptureException):
        communicate.capture_error.emit()
    name = task.name
    if not is_trigger_task:
        task._last_run_failed = True
    task.running = False
    task.disable()
    params = None
    if isinstance(error, HotkeyConfigException):
        message = "{key} is invalid, please check the hotkey config!"
        params = {"key": error.key}
    else:
        message = str(error)
    communicate.notification.emit(message, name, True, True, None, params, None)
    task.info_set(task._app.tr("Error"), message)
    if not returned:
        _record_interrupted(task, is_trigger_task, "失败")
    logger.error(f"{name} exception stopped", error)
    frame = executor._frame if executor._frame is not None else executor._last_frame
    if frame is not None:
        communicate.screenshot.emit(
            frame, f"error/error_{type(task).__name__}_{type(error).__name__}", True, None
        )
    from ok import og

    headless = bool(
        getattr(og, "ok", None) is not None
        and callable(getattr(og.ok, "should_init_task_manager_headless", None))
        and og.ok.should_init_task_manager_headless()
    )
    if (not is_trigger_task and not headless
            and executor.basic_options.get(FAILURE_PROMPT_OPTION, True)):
        # The app's own failure dialog stays behind the game window;
        # raise an always-on-top box so a crash is actually noticed.
        show_task_failure_alert(name, message)
    executor.current_task = None
    communicate.task.emit(None)


def _execute(self):
    from src.tasks.run_history import record_finished_task

    logger.info("start execute")
    while not self.exit_event.is_set():
        wake_version = self._get_wake_version()
        job = self._pop_job()
        if job is not None:
            self._run_job(job)
            continue
        if self.paused or self._exclusive_owner is not None:
            self._wait_for_activity(1, wake_version)
            continue
        task, cycled, is_trigger_task = self.next_task()
        if not task:
            if self.scene is not None:
                self.scene.observe_home(self)
            self._wait_for_activity(self.next_trigger_delay(), wake_version)
            continue
        if cycled or time.time() - self._last_frame_time > 0.2:
            self.reset_scene()
        run_state = {"returned": False}
        pin = None
        try:
            self._last_frame = self._frame
            if not is_trigger_task and defer_until_login(task):
                communicate.task.emit(task)
                continue
            task.start_time = time.time()
            if not is_trigger_task:
                task._last_run_failed = False
            task.running = True
            self.current_task = task
            if not is_trigger_task:
                communicate.task.emit(task)
                pin = _pin_child_game(self)
            self._prepare_task_for_run(is_trigger_task)
            if _acquire_initial_frame(self, cycled, is_trigger_task):
                continue
            if is_trigger_task:
                if task.run():
                    self.trigger_task_index = -1
                    self.reset_scene()
                    continue
            else:
                result = _run_onetime_task(task, record_finished_task, run_state)
                _, task._last_run_failed = _exit_after_task_message(task, result)
                _handle_exit_after_task(self, task, result)
        except TaskDisabledException as error:
            _handle_task_disabled(self, task, is_trigger_task, run_state["returned"], error)
        except FinishedException:
            logger.info("FinishedException, breaking")
            if not run_state["returned"]:
                _record_interrupted(task, is_trigger_task, "已中止")
            break
        except Exception as error:
            _handle_task_exception(self, task, is_trigger_task, run_state["returned"], error)
        finally:
            if pin is not None:
                pin.close()
            self._finish_task(task, is_trigger_task)
    self.destroy()


def _record_interrupted(task, is_trigger_task, status):
    if is_trigger_task:
        return
    try:
        # task_done only reports normal returns; keep that framework contract unchanged.
        from src.tasks.run_history import default_store

        default_store().record_task_done(task, ok=False, status=status)
    except Exception as error:
        logger.error(f"record interrupted task failed: {error}")


def _finish_task(self, task, is_trigger_task):
    if self.current_task is None and not task.running:
        return
    task.running = False
    self.current_task = None
    if not is_trigger_task:
        communicate.task.emit(task)
    elif after_trigger := getattr(task, "after_trigger", None):
        after_trigger()


def enable_executor_cleanup() -> None:
    TaskExecutor.execute = _execute
    TaskExecutor._finish_task = _finish_task
